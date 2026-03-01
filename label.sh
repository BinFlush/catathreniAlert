#!/usr/bin/env bash
set -u
set -o pipefail

# Resolve the directory this script lives in (repo root if you put it there)
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

CAPTURES_DIR="${SCRIPT_DIR}/captures"
YES_DIR="${CAPTURES_DIR}/labeled/yes"
NO_DIR="${CAPTURES_DIR}/labeled/no"

SPEED=1
BAR_W=60

mkdir -p "$YES_DIR" "$NO_DIR"
shopt -s nullglob

# Work from captures dir so *.wav matches the same way as before
cd "$CAPTURES_DIR"

mapfile -t FILES < <(printf '%s\n' *.wav | sort)

# History stack entries: "index<TAB>src_abs<TAB>dst_abs"
declare -a HISTORY=()

get_duration_sec() {
  local f="$1"
  ffprobe -v error -show_entries format=duration -of csv=p=0 "$f" 2>/dev/null || true
}

draw_bar() {
  local elapsed="$1" total="$2"
  if [[ -z "$total" ]]; then
    printf "\r[%-${BAR_W}s] --:--/--:--  " ""
    return
  fi

  local filled
  filled="$(awk -v e="$elapsed" -v t="$total" -v w="$BAR_W" '
    BEGIN {
      if (t <= 0) { print 0; exit }
      r = e/t; if (r < 0) r = 0; if (r > 1) r = 1;
      print int(r*w + 0.5)
    }')"

  local empty=$((BAR_W - filled))
  local e_s t_s
  e_s="$(awk -v x="$elapsed" 'BEGIN{ if(x<0)x=0; printf "%d", int(x+0.5)}')"
  t_s="$(awk -v x="$total"    'BEGIN{ if(x<0)x=0; printf "%d", int(x+0.5)}')"

  local e_mm=$((e_s/60)) e_ss=$((e_s%60))
  local t_mm=$((t_s/60)) t_ss=$((t_s%60))

  printf "\r["
  printf "%0.s#" $(seq 1 "$filled")
  printf "%0.s-" $(seq 1 "$empty")
  printf "] %02d:%02d/%02d:%02d (speed: $SPEED) " "$e_mm" "$e_ss" "$t_mm" "$t_ss"
}

play_file() {
  local f="$1"
  mpv --really-quiet --speed="$SPEED" --no-video "$f" >/dev/null 2>&1 &
  printf '%s' "$!"
}

stop_playback() {
  local pid="$1"
  if kill -0 "$pid" 2>/dev/null; then
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
  fi
}

undo_last() {
  while true; do
    local n=${#HISTORY[@]}
    if (( n == 0 )); then
      echo "Nothing to undo."
      return 1
    fi

    local entry="${HISTORY[$((n-1))]}"
    unset 'HISTORY[$((n-1))]'
    HISTORY=("${HISTORY[@]}")

    local idx src_abs dst_abs
    idx="$(printf '%s' "$entry" | cut -f1)"
    src_abs="$(printf '%s' "$entry" | cut -f2)"
    dst_abs="$(printf '%s' "$entry" | cut -f3)"

    if [[ ! -e "$dst_abs" ]]; then
      continue
    fi

    mv -- "$dst_abs" "$(dirname "$src_abs")/"
    printf '%s' "$idx"
    return 0
  done
}

i=0
while (( i < ${#FILES[@]} )); do
  f="${FILES[$i]}"

  if [[ ! -e "$f" ]]; then
    (( i++ ))
    continue
  fi

  while true; do
    echo
    echo "[$((i+1))/${#FILES[@]}] Playing: $f"
    echo "Keys anytime: y=yes, n=no, r=replay, u=undo, q=quit"

    dur="$(get_duration_sec "$f")"
    if [[ -n "$dur" ]]; then
      dur_eff="$(awk -v d="$dur" -v s="$SPEED" 'BEGIN{ if(s<=0)s=1; printf "%.6f", d/s }')"
    else
      dur_eff=""
    fi

    start_ns="$(date +%s%N)"
    last_draw_ns=0

    pid="$(play_file "$f")"
    ans=""

    while kill -0 "$pid" 2>/dev/null; do
      now_ns="$(date +%s%N)"
      if (( now_ns - last_draw_ns > 200000000 )); then
        elapsed="$(awk -v a="$start_ns" -v b="$now_ns" 'BEGIN{ printf "%.3f", (b-a)/1e9 }')"
        draw_bar "$elapsed" "$dur_eff"
        last_draw_ns="$now_ns"
      fi

      if read -r -n1 -s -t 0.1 ans; then
        case "$ans" in
          y|Y|n|N|r|R|u|U|q|Q) ;;
          *) ans="";;
        esac
        if [[ -n "$ans" ]]; then
          stop_playback "$pid"
          break
        fi
      fi
    done

    draw_bar "${dur_eff:-0}" "${dur_eff:-}"
    echo

    if [[ -z "$ans" ]]; then
      printf "[y]es / [n]o / [r]eplay / [u]ndo / [q]uit: "
      read -r -n1 -s ans
      echo
    fi

    case "$ans" in
      y|Y)
        src_abs="$CAPTURES_DIR/$f"
        dst_abs="$YES_DIR/$(basename "$f")"
        mv -- "$f" "$YES_DIR/"
        HISTORY+=("$i	$src_abs	$dst_abs")
        (( i++ ))
        break
        ;;
      n|N)
        src_abs="$CAPTURES_DIR/$f"
        dst_abs="$NO_DIR/$(basename "$f")"
        mv -- "$f" "$NO_DIR/"
        HISTORY+=("$i	$src_abs	$dst_abs")
        (( i++ ))
        break
        ;;
      r|R)
        continue
        ;;
      u|U)
        undone_idx="$(undo_last || true)"
        if [[ -n "$undone_idx" ]]; then
          i="$undone_idx"
          f="${FILES[$i]}"
        fi
        continue
        ;;
      q|Q)
        echo "Stopping."
        exit 0
        ;;
    esac
  done
done

echo "Done."
