# Final test of damped_1, fixed on 2026-12-24 22:50 while the run was at 0.8 h. Run from "Modular Stratego/":
#   bash ../runs/damped_1/final_test.sh <pid of the trainer>
# PRIMARY: damped_1 with its own setups vs ppo_5_10x128 on the default bank, sampled, no safety filter, 2 fresh seeds x
# 2000 games. Everything after it is context. The web model is replaced only at >= 53% on both seeds and no loss of
# ground against the experts.
export FOR_DISABLE_CONSOLE_CTRL_HANDLER=1
PY="${PY:-python}"   # a Python with torch + CUDA
D=../runs/damped_1; NEW=$D/net_final.pt; OLD=../runs/ppo_5_10x128/net_final.pt; E3="../runs/ppo_2/expert_styles.json#1"
while tasklist //FI "PID eq $1" 2>/dev/null | grep -q python; do sleep 15; done
if ! grep -q "^\[damped\] stopped" ../runs/damped_1.out; then echo "the run did not finish; no final test"; exit 1; fi
O=$D/final_test.out
echo "=== PRIMARY: complete player vs ppo_5_10x128" >> $O
"$PY" -m vec.verify $NEW $OLD --setups-a $D/setups.pt --games 2000 --out $D/verify_shipped.json >> $O 2>&1
echo "=== default bank on both sides" >> $O
"$PY" -m vec.verify $NEW $OLD --games 1000 --modes sampled_raw greedy_raw --out $D/verify_shipped_oldbank.json >> $O 2>&1
echo "=== vs the network the run started from, each with its own setups" >> $O
"$PY" -m vec.verify $NEW ../runs/e4_pool/net_final.pt --setups-a $D/setups.pt --setups-b ../runs/e4_pool/setups.pt \
  --games 1000 --modes sampled_raw greedy_raw --out $D/verify_start.json >> $O 2>&1
echo "=== scripted experts: new player, then the shipped one" >> $O
for X in expert "$E3"; do
  "$PY" -m vec.verify $NEW "$X" --setups-a $D/setups.pt --games 1000 --modes sampled_raw >> $O 2>&1
  "$PY" -m vec.verify $OLD "$X" --games 1000 --modes sampled_raw >> $O 2>&1
done
echo "=== value calibration" >> $O
"$PY" $D/calib.py 768 $NEW,$D/setups.pt >> $O 2>&1
echo "TESTS DONE $(date)" >> $O
echo "=== search on top (200 rollouts of 10 plies, its own network in the rollouts, as on the web page's Quick level)" >> $O
S1=$(( (RANDOM * 32768 + RANDOM) % 900000 + 1000 )); S2=$(( (RANDOM * 32768 + RANDOM) % 900000 + 1000 ))
"$PY" -m vec.search --net $NEW --opp $OLD --setups-a $D/setups.pt --games 200 --rollouts 200 --depth 10 --seed $S1 --out ../runs/search/tests.jsonl >> $O 2>&1
"$PY" -m vec.search --net $NEW --setups-a $D/setups.pt --setups-b $D/setups.pt --games 200 --rollouts 200 --depth 10 --seed $S2 --out ../runs/search/tests.jsonl >> $O 2>&1
echo "ALL DONE $(date)" >> $O
grep "PRIMARY\|verdict\|\[search\]\|score\|DONE" $O | cut -c1-260 | tail -40
