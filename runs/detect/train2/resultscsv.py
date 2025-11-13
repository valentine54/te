import matplotlib
matplotlib.use('Agg')  # avoid Tkinter
import matplotlib.pyplot as plt
import pandas as pd

# Load CSV
df = pd.read_csv("runs/detect/train2/results.csv")

# Remove extra spaces in column names
df.columns = [c.strip() for c in df.columns]

# Use index as x-axis if no proper epoch column
x = df.index

# Plot training losses
plt.figure(figsize=(12,5))
plt.plot(x, df['train/box_loss'], label='Box Loss')
plt.plot(x, df['train/cls_loss'], label='Cls Loss')
plt.plot(x, df['train/dfl_loss'], label='DFL Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('YOLOv8 Training Losses')
plt.legend()
plt.grid(True)
plt.savefig("losses.png")
plt.close()

# Plot metrics
plt.figure(figsize=(12,5))
plt.plot(x, df['metrics/mAP50(B)'], label='mAP@0.5')
plt.plot(x, df['metrics/mAP50-95(B)'], label='mAP@0.5:0.95')
plt.plot(x, df['metrics/precision(B)'], label='Precision')
plt.plot(x, df['metrics/recall(B)'], label='Recall')
plt.xlabel('Epoch')
plt.ylabel('Metric')
plt.title('YOLOv8 Training Metrics')
plt.legend()
plt.grid(True)
plt.savefig("metrics.png")
plt.close()

print("Plots saved as losses.png and metrics.png")
