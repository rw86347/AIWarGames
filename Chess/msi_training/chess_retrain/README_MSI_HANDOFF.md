# Chess Retrain — MSI RTX 4090 Handoff (MLP + HalfKP NNUE)

All generated position shards (\`shards/shard_*.npz\`) contain BOTH the 773-feature encoding AND a 33-byte canonical \`board_packed\` state (and \`train_nnue.py\` also decodes earlier shards automatically), so **100% of positions generated on Mac are reusable for HalfKP NNUE on MSI RTX 4090!**

## Running on Mac Right Now
- **Model (live):** \`773 -> 512 (SCReLU) -> 32 (SCReLU) -> 1\` (\`eval_scale = 400.0\`)
- **Growing Horizon (\`gen_data.py --depth 0\`):**
  - Shards 0–9 (< 100k pos): depth **10**
  - Shards 10–29 (100k–300k pos): depth **12**
  - Shards 30–69 (300k–700k pos): depth **14**
  - Shards 70+ (700k+ pos): depth **16**
- **Live Elo Benchmark (\`bench_elo.py\`):** Runs after the first training round and every 5 shards (~50k pos), logging to \`train.log\` and \`checkpoints/elo_history.csv\`.

## When Home — Launch Master-Strength HalfKP NNUE on MSI RTX 4090
1. Stop Mac background pipeline:
   \`\`\`bash
   kill $(cat /Users/rwilson/Dropbox/dev/chess_retrain/pipeline.pid) $(cat /Users/rwilson/Dropbox/dev/chess_retrain/gen.pid) 2>/dev/null || true
   \`\`\`
2. Sync workspace to MSI:
   \`\`\`bash
   rsync -avz /Users/rwilson/Dropbox/dev/chess_retrain/ msi:~/chess_retrain/
   \`\`\`
3. On MSI — scale up Stockfish data generation (16+ CPU workers, growing horizon up to depth 16):
   \`\`\`bash
   cd ~/chess_retrain
   nohup python3 -u gen_data.py --stockfish $(which stockfish) --shards-dir ./shards --workers 16 --depth 0 --shard-size 50000 >> gen_msi.log 2>&1 &
   \`\`\`
4. On MSI — train **HalfKP NNUE** (\`40960 -> 256x2 [STM, NSTM] -> 32 -> 32 -> 1 SCReLU\`) on RTX 4090 CUDA:
   \`\`\`bash
   cd ~/chess_retrain/nnue_halfkp
   python3 -u train_nnue.py --shards-dir ../shards --ckpt-dir ./checkpoints --epochs 40 --batch-size 8192 --lr 1.5e-3 --device cuda
   \`\`\`
   This exports \`nnue_halfkp/checkpoints/chess_nnue.bin\` (\`"CDNNUE01"\` binary format), which drops straight into \`ChessDuelShim.c\` using \`nnue_halfkp/nnue_eval.h\` (incremental O(1) ARM NEON accumulator).
