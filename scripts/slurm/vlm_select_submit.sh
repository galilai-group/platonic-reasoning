#!/bin/bash
# Submit, once each, the tests that scripts/vlm_select.py <arm> asks for.
#   scripts/slurm/vlm_select_submit.sh <arm>
cd "${PLATONIC_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}" || exit 1
done=runs/vlm_select_submitted.txt
touch $done
while IFS='|' read -r v args; do
    [ -z "$v" ] && continue
    grep -qxF "$v|$args" $done && continue
    n=$(echo "$args" | sed 's/.*--domain \([^ ]*\).*--model \([^ ]*\).*/\1-\2/')
    j=$(TIME=8:00:00 bash scripts/slurm/vlmft_submit.sh "vlmtest-$1-$n-k${args%% *}" "$v" "$args" 2>/dev/null)
    echo "$v|$args" >> $done
    echo "$j $v|$args"
done < "runs/vlm_select_$1_todo.txt"
