#!/usr/bin/env bash
# Event-grid experiment for one symbol: tapes -> Attn-LOB pre-training -> RL agents.
#
#   DATA=<Part 1 dataset root> RUNS=<output root outside the repo> \
#       scripts/run_event_experiment.sh [tapes|pretrain|train|baselines|all]
#
# Everything written goes under $RUNS, which must be outside the repository: tapes hold
# row-level decoded market data and stay on the authorized machine.
#
# Each date gets two tapes from the same replay: a 10-second tape that is checked
# level by level against the Part 1 snapshots (the build fails if they disagree), and
# the event tape (one decision every $EVERY book events) that the models use.
set -euo pipefail

: "${DATA:?set DATA to the Part 1 dataset root}"
: "${RUNS:?set RUNS to an output folder outside the repository}"
SYMBOL=${SYMBOL:-NVDA}
EVERY=${EVERY:-100}
TRAIN_DATES=${TRAIN_DATES:-"20250318 20250319"}
VAL_DATES=${VAL_DATES:-"20250321"}
TEST_DATES=${TEST_DATES:-"20250407 20250425"}
THREADS=${THREADS:-16}
STRIDE=${STRIDE:-2}
EPOCHS=${EPOCHS:-20}
EPISODE_LEN=${EPISODE_LEN:-2000}
CPPO_UPDATES=${CPPO_UPDATES:-100}
DDQN_STEPS=${DDQN_STEPS:-600000}
TRAIN_MODE=${TRAIN_MODE:-queue}
STEP=${1:-all}

REPO=$(cd "$(dirname "$0")/.." && pwd)
MODEL_REPO=${MODEL_REPO:-"$REPO/../market-making-paper-replication"}
export PYTHONPATH="$REPO/src:$MODEL_REPO/src${PYTHONPATH:+:$PYTHONPATH}"

TAG="${SYMBOL}_ev${EVERY}"
# Optional intraday window for the event tape, in seconds after local midnight
# (e.g. START_SECONDS=36000 END_SECONDS=41400 for 10:00-11:30). Unset: the tape
# builder's regular-session default. The 10-second check tape always covers the day.
WINDOW_ARGS=""
if [ -n "${START_SECONDS:-}" ] || [ -n "${END_SECONDS:-}" ]; then
    START_SECONDS=${START_SECONDS:-34200}
    END_SECONDS=${END_SECONDS:-57600}
    TAG="${TAG}_${START_SECONDS}-${END_SECONDS}"
    WINDOW_ARGS="--start-seconds $START_SECONDS --end-seconds $END_SECONDS"
fi
CHECK_DIR="$RUNS/tapes_10s"
TAPE_DIR="$RUNS/tapes_$TAG"
NAME=${NAME:-}  # optional suffix that keeps several pre-training variants apart
PRETRAIN_DIR="$RUNS/pretrain_$TAG$NAME"
VARIANT=${VARIANT:-}  # optional suffix for a second scoring of the same backbone
RL_DIR="$RUNS/rl_${TAG}_${TRAIN_MODE}$NAME$VARIANT"
LOG_DIR="$RUNS/logs"
mkdir -p "$CHECK_DIR" "$TAPE_DIR" "$LOG_DIR"

build_tapes() {
    local pids=() date
    for date in $TRAIN_DATES $VAL_DATES $TEST_DATES; do
        (
            if [ ! -s "$CHECK_DIR/${SYMBOL}_$date.json.gz" ]; then
                python -m marketmaker.execution.build_tape --mbo-root "$DATA" \
                    --symbol "$SYMBOL" --session "$date" --check-snapshots \
                    --output "$CHECK_DIR/${SYMBOL}_$date.json.gz" \
                    >"$LOG_DIR/tape10s_${SYMBOL}_$date.json"
            fi
            if [ ! -s "$TAPE_DIR/${SYMBOL}_$date.json.gz" ]; then
                python -m marketmaker.execution.build_tape --mbo-root "$DATA" \
                    --symbol "$SYMBOL" --session "$date" --sample-events "$EVERY" \
                    $WINDOW_ARGS \
                    --output "$TAPE_DIR/${SYMBOL}_$date.json.gz" \
                    >"$LOG_DIR/tape_${TAG}_$date.json"
            fi
        ) 2>"$LOG_DIR/tape_${TAG}_$date.err" &
        pids+=("$!")
    done
    local failed=0 pid
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    if [ "$failed" -ne 0 ]; then
        echo "tape build failed; see $LOG_DIR/tape_${TAG}_*.err" >&2
        exit 1
    fi
    python "$REPO/scripts/summarize_tapes.py" "$LOG_DIR" "$SYMBOL" "$TAG"
}

pretrain() {
    # shellcheck disable=SC2086
    python -m marketmaker.model.pretrain --tapes "$TAPE_DIR" --out "$PRETRAIN_DIR" \
        --val-dates $VAL_DATES --test-dates $TEST_DATES \
        --threads "$THREADS" --stride "$STRIDE" --epochs "$EPOCHS" ${PRETRAIN_ARGS:-} \
        2>"$LOG_DIR/pretrain_$TAG$NAME.err" | tee "$LOG_DIR/pretrain_$TAG$NAME.json"
}

train() {
    # shellcheck disable=SC2086
    python -m marketmaker.model.run --tapes "$TAPE_DIR" --out "$RL_DIR" \
        --checkpoint "$PRETRAIN_DIR/attn_lob.pt" \
        --val-dates $VAL_DATES --test-dates $TEST_DATES \
        --train-mode "$TRAIN_MODE" --episode-len "$EPISODE_LEN" \
        --cppo-updates "$CPPO_UPDATES" --ddqn-steps "$DDQN_STEPS" ${RL_ARGS:-} \
        2>"$LOG_DIR/rl_${TAG}_$TRAIN_MODE$NAME$VARIANT.err" |
        tee "$LOG_DIR/rl_${TAG}_$TRAIN_MODE$NAME$VARIANT.json"
}

baselines() {
    # Rule-based policies only: no backbone checkpoint and no agent training.
    # shellcheck disable=SC2086
    python -m marketmaker.model.run --tapes "$TAPE_DIR" --out "$RL_DIR" \
        --baselines-only --val-dates $VAL_DATES --test-dates $TEST_DATES \
        --train-mode "$TRAIN_MODE" --episode-len "$EPISODE_LEN" ${RL_ARGS:-} \
        2>"$LOG_DIR/rl_${TAG}_$TRAIN_MODE$NAME$VARIANT.err" |
        tee "$LOG_DIR/rl_${TAG}_$TRAIN_MODE$NAME$VARIANT.json"
}

case "$STEP" in
    tapes) build_tapes ;;
    baselines) baselines ;;
    pretrain) pretrain ;;
    train) train ;;
    all) build_tapes && pretrain && train ;;
    *) echo "unknown step: $STEP" >&2; exit 2 ;;
esac
