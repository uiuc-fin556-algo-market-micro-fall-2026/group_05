#!/usr/bin/env bash
# Run matrix behind the final report, for one symbol, on the eleven-session split:
#
#   train 03-18 03-19 03-21 03-24 03-25 | validate 03-27 04-02 |
#   test 04-10 04-22 04-25, with 04-07 (tariff sell-off) reported apart as a stress day
#
#   DATA=<Part 1 dataset root> RUNS=<output root outside the repo> \
#       scripts/run_final_report.sh SYMBOL STEP
#
# The tape folder under $RUNS must hold exactly those eleven sessions (every tape that
# is not a validation or test date trains) and `run_event_experiment.sh pretrain` must
# have been run with the same NAME. Steps start their jobs in parallel and wait:
#
#   baselines  rule policies only, with the Avellaneda-Stoikov grid; the member of each
#              family to report is the one chosen on the validation dates
#   seeds      C-PPO and D-DQN for each seed in $SEEDS (default "0 1 2")
#   ladder     seed 0 again at other training budgets ($LADDER, in C-PPO updates;
#              0 is the untrained agent), as the convergence evidence
#   latency    the seed-0 agents and the rule policies scored again with 5 ms latency
#   zeta       seed 0 with a ten times smaller inventory penalty
#   tune       candidates for model selection: each setting in $TUNE (default: all of
#              them) for each seed in $TUNE_SEEDS (default "0 1"), trained with ten
#              checkpoints scored on the validation dates; the test dates are not scored
#   tuned      the agents picked by scripts/select_tuned.py, scored on every date under
#              queue fills with zero and with 5 ms latency (two quick runs), and under
#              all three fill rules (a slower third run)
#   latency_tuned  only the 5 ms scoring of the picked agents and of the rule policies
set -euo pipefail

SYMBOL=${1:?usage: run_final_report.sh SYMBOL STEP}
STEP=${2:?usage: run_final_report.sh SYMBOL STEP}
: "${RUNS:?set RUNS to an output folder outside the repository}"
HERE=$(cd "$(dirname "$0")" && pwd)

export SYMBOL
export EVERY=${EVERY:-10}
export NAME=${NAME:-_f}
export VAL_DATES=${VAL_DATES:-"20250327 20250402"}
export TEST_DATES=${TEST_DATES:-"20250407 20250410 20250422 20250425"}
# The RL code has no thread option; a few threads per job and many jobs side by side.
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}

TAG="${SYMBOL}_ev${EVERY}"
case "$SYMBOL" in
    NVDA)  # about half a basis point of half spread: the busiest 90 minutes are enough
        export START_SECONDS=36000 END_SECONDS=41400
        export EPISODE_LEN=${EPISODE_LEN:-5000}
        LIMITS=${LIMITS:-}
        UPDATES=${UPDATES:-100}
        DDQN=${DDQN:-2000000}
        TAG="${TAG}_${START_SECONDS}-${END_SECONDS}"
        ;;
    INTC)  # one-tick spread most of the day: quotes limited to four cents wide
        export EPISODE_LEN=${EPISODE_LEN:-2000}
        LIMITS=${LIMITS:-"--max-spread 0.04 --max-bias 0.02"}
        UPDATES=${UPDATES:-100}
        DDQN=${DDQN:-1000000}
        ;;
    *)
        : "${EPISODE_LEN:?set EPISODE_LEN for $SYMBOL}"
        export EPISODE_LEN
        LIMITS=${LIMITS:-}
        UPDATES=${UPDATES:-100}
        DDQN=${DDQN:-1000000}
        ;;
esac
SEED0_DIR="$RUNS/rl_${TAG}_queue${NAME}_s0"
TUNED_DIR="$RUNS/rl_${TAG}_queue${NAME}_tunedsrc"

launch() {  # variant, C-PPO updates, D-DQN steps, extra arguments, event-script step
    VARIANT=$1 CPPO_UPDATES=$2 DDQN_STEPS=$3 RL_ARGS="$LIMITS $4" \
        "$HERE/run_event_experiment.sh" "$5" >/dev/null &
}

case "$STEP" in
    baselines)
        launch _base 0 0 "--as-grid" baselines
        ;;
    seeds)
        for seed in ${SEEDS:-0 1 2}; do
            launch "_s$seed" "$UPDATES" "$DDQN" "--seed $seed" train
        done
        ;;
    ladder)
        for updates in ${LADDER:-0 50 200}; do
            steps=$((DDQN * updates / UPDATES))
            launch "_s0_b$updates" "$updates" "$steps" "--seed 0" train
        done
        ;;
    latency)
        launch _s0_lat5 0 0 "--seed 0 --agents $SEED0_DIR --latency-us 5000" train
        # SKIP_BASE=1: the rule policies were already scored by latency_tuned.
        [ -n "${SKIP_BASE:-}" ] || launch _base_lat5 0 0 "--as-grid --latency-us 5000" baselines
        ;;
    zeta)
        launch _s0_z001 "$UPDATES" "$DDQN" "--seed 0 --zeta 0.001" train
        ;;
    tune)
        # r: the reference settings, so the only change is which checkpoint is kept.
        # g: discount 0.999 (an episode is thousands of decisions; 0.99 looks 100 ahead).
        # x: D-DQN explores for half of training, replays half of it and syncs the target
        #    every 5,000 steps; C-PPO takes smaller, clipped gradient steps.
        # xg: both. xs: x with rewards ten times smaller (same objective, smaller targets).
        # h20, h100: an exploratory action is kept 20 or 100 decisions, so that training
        #    also holds a queue place (a fresh draw every decision joins the back each time).
        # h100e: h100 with 1% instead of 5% random decisions at the end of D-DQN training.
        half=$((DDQN / 2))
        x="ddqn_eps_steps=$half ddqn_replay=$half ddqn_sync=5000 cppo_lr=1e-4 cppo_clip=0.5"
        for id in ${TUNE:-r g x xg xs}; do
            case "$id" in
                r) set_args="" extra="" ;;
                g) set_args="gamma=0.999" extra="" ;;
                x) set_args="$x" extra="" ;;
                xg) set_args="$x gamma=0.999" extra="" ;;
                xs) set_args="$x" extra="--reward-scale 0.1 --zeta 0.001" ;;
                h20) set_args="hold=20" extra="" ;;
                h100) set_args="hold=100" extra="" ;;
                h100e) set_args="hold=100 ddqn_eps_final=0.01" extra="" ;;
                *) echo "unknown setting: $id" >&2; exit 2 ;;
            esac
            for seed in ${TUNE_SEEDS:-0 1}; do
                launch "_tune_${id}_s$seed" "$UPDATES" "$DDQN" \
                    "--seed $seed $extra --agents-only --validation-only --set checkpoints=10 $set_args" \
                    train
            done
        done
        ;;
    tuned)
        launch _tuned 0 0 "--agents $TUNED_DIR --agents-only --fill-modes queue" train
        launch _tuned_lat5 0 0 \
            "--agents $TUNED_DIR --agents-only --fill-modes queue --latency-us 5000" train
        launch _tuned_modes 0 0 "--agents $TUNED_DIR --agents-only" train
        ;;
    latency_tuned)
        launch _tuned_lat5 0 0 \
            "--agents $TUNED_DIR --agents-only --fill-modes queue --latency-us 5000" train
        launch _base_lat5 0 0 "--as-grid --latency-us 5000" baselines
        ;;
    *)
        echo "unknown step: $STEP" >&2
        exit 2
        ;;
esac

failed=0
for job in $(jobs -p); do wait "$job" || failed=1; done
exit "$failed"
