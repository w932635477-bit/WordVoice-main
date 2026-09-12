#!/bin/bash
# 训中守门人(runbook「训中验证」段):三态监听 + 盘量 + 新 ckpt 检测
#   → 第一个 ckpt 自动 P2 快检(白存盘防线前移 1.3h)
#   → epoch 0/2/4/6/8/9 自动 CPU 探针(gen_probe.py,人耳听 probe_out/)
# 用法:首训起跑后,tmux 另开窗口 bash train_guard.sh(冒烟段不挂,冒烟尾手动自验一次探针)
cd "$(dirname "$0")"
LOG=${LOG:-firsttrain_run.log}
GUARD=train_guard.log
# 跨 run 污染根治:guard 判 DONE 靠 grep 本文件,append 复用旧 log 会让上一 run 的
# DONE epN 标记让新 run 全跳过探针(9-12 实锤)——启动即归档旧 log,新 run 从零记
[ -f "$GUARD" ] && mv "$GUARD" "${GUARD%.log}_$(date '+%m%d_%H%M%S').bak"
CKPT_DIR=train_results/exp/wordvoice_llm
# 探针点/末 epoch 可用环境变量覆盖(如 3 epoch 跑:PROBE_EPOCHS="0 1 2" FINAL_EPOCH=2 bash train_guard.sh)
PROBE_EPOCHS=" ${PROBE_EPOCHS:-0 2 4 6 8 9} "
P2_DONE=0
LAST_ERR=0

echo "[$(date '+%H:%M:%S')] guard 启动:三态+盘量(<15G)+P2前移+探针epoch{$PROBE_EPOCHS}" >> $GUARD
# firsttrain 的 stage0-3 数据处理期(约0.5-2h)没有 train.py 进程,先等它出现再进入死活监听
until pgrep -f "bin/train.py" > /dev/null; do
  sleep 30
done
echo "[$(date '+%H:%M:%S')] 训练进程已出现,进入三态监听" >> $GUARD
while true; do
  # 三态之「死」
  pgrep -f "bin/train.py" > /dev/null || { echo "[$(date '+%H:%M:%S')] ⛔ TRAIN DEAD——看 $LOG 尾部" >> $GUARD; break; }
  # 三态之「报错」(计数锚点,只记增量)
  # ponytail: grep -c 零匹配时打印 0 且退出码 1,|| echo 0 会拼出 "0\n0" 炸整数比较——改 || true + 空值兜底
  N=$(grep -cE "Traceback|CUDA out of memory" $LOG 2>/dev/null || true); N=${N:-0}
  if [ "$N" -gt "$LAST_ERR" ]; then
    echo "[$(date '+%H:%M:%S')] ⛔ 日志报错(x$N),tail 30 行:" >> $GUARD
    tail -30 $LOG >> $GUARD
    LAST_ERR=$N
  fi
  # 盘量(ckpt 总账:11×1.9G≈21G,torch_ddp 只存权重)
  AVAIL=$(df -BG /root/autodl-tmp | awk 'NR==2{gsub("G","",$4); print $4}')
  [ "$AVAIL" -lt 15 ] && echo "[$(date '+%H:%M:%S')] ⚠️ 磁盘余量 ${AVAIL}G < 15G,准备停训取 ckpt" >> $GUARD

  # 新 ckpt → P2 快检一次 + 隔 epoch 探针
  for f in $CKPT_DIR/epoch_*_whole.pt; do
    [ -e "$f" ] || continue
    ep=$(basename "$f" | sed 's/epoch_\([0-9]*\)_whole.pt/\1/')
    grep -q "DONE ep$ep " $GUARD && continue
    echo "[$(date '+%H:%M:%S')] 新 ckpt: $(basename $f)" >> $GUARD
    if [ "$P2_DONE" = "0" ]; then
      echo "[$(date '+%H:%M:%S')] P2 快检(白存盘防线前移):" >> $GUARD
      python ckpt_load_check.py >> $GUARD 2>&1 && P2_DONE=1
    fi
    if echo "$PROBE_EPOCHS" | grep -q " $ep "; then
      echo "[$(date '+%H:%M:%S')] 🔬 epoch $ep 探针(CPU 不抢显存,约 5-10min)→ probe_out/" >> $GUARD
      # §6.4:探针一律走 gen_probe2.py 字级条件路径(v1 对微调 ckpt 分布外必静音,仅存档)
      # §6.1:taskset 限核,防 CPU 探针抢训练 dataloader(ep2 十次重启事故)
      taskset -c 0-3 python gen_probe2.py "$f" >> $GUARD 2>&1
    fi
    echo "DONE ep$ep $(date '+%H:%M:%S')" >> $GUARD
  done

  # 全部落盘(末 epoch 判定可用 FINAL_EPOCH 覆盖),guard 收工
  if grep -q "DONE ep${FINAL_EPOCH:-9} " $GUARD; then
    echo "[$(date '+%H:%M:%S')] ✅ 全部 epoch 落盘+末次探针完成,guard 退出" >> $GUARD
    break
  fi
  sleep 60
done
