## Approach
- Dataset was labelled using Label Studio, hosted on a local machine.
- Dataset was exported in COCO + Images format, and extracted to a directory.
- This script was run with conda from the parent directory with `python finetune-detector.py --data-dir ./images --train-ann ./annotations.json --epochs 10 --batch-size 8`
- Output 