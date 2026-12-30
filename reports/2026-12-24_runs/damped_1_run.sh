# damped_1: start OR resume (it continues from state.pt). Run from "Modular Stratego/":  bash ../runs/damped_1/run.sh
# Pause: create ../runs/damped_1/STOP (it finishes the iteration, saves and exits). Then run
#   bash ../runs/damped_1/final_test.sh <pid of the trainer>   to queue the final test behind it.
export FOR_DISABLE_CONSOLE_CTRL_HANDLER=1
PY="${PY:-python}"   # a Python with torch + CUDA
"$PY" -m vec.damped --out ../runs/damped_1 --init ../runs/e4_pool/net_final.pt --hours 8 --eval-every-min 45 --eval-games 1000 \
 --lam-adv 0.85 --lam-val 0.95 --alpha 0.01 --alpha-end 0.002 --lr 1e-4 --lr-end 2e-5 --ema 0.99 --value-extra 0.125 \
 --setup-pool 2048 --setup-init ../runs/e4_pool/setups.pt --setup-tau 0.02 --setup-tau-end 0.01 \
 --eval-ref shipped=../runs/ppo_5_10x128/net_final.pt lam=../runs/e4_lam/net_final.pt --seed 31 >> ../runs/damped_1.out 2>&1
echo "exit $?"; tail -3 ../runs/damped_1.out | cut -c1-500
