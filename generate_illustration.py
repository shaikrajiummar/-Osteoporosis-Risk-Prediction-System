import matplotlib.pyplot as plt
import numpy as np
import os

def generate_bone_microstructure():
    # Create assets dir if not exists
    if not os.path.exists("assets"):
        os.makedirs("assets")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))
    
    # Healthy Bone (Dense)
    # Generate interconnected network-like structure
    np.random.seed(42)
    # 500 points
    x1 = np.random.rand(800)
    y1 = np.random.rand(800)
    ax1.scatter(x1, y1, c='#e0e0e0', s=50, alpha=0.8, edgecolors='#a0a0a0')
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.set_facecolor('#2c3e50')
    ax1.set_title("Healthy Bone (Dense Microstructure)", color='white')
    ax1.axis('off')

    # Osteoporotic Bone (Porous)
    # Fewer points, larger gaps
    x2 = np.random.rand(300)
    y2 = np.random.rand(300)
    ax2.scatter(x2, y2, c='#e0e0e0', s=50, alpha=0.6, edgecolors='#a0a0a0')
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.set_facecolor('#2c3e50')
    ax2.set_title("Osteoporosis (Porous/Brittle)", color='white')
    ax2.axis('off')

    plt.tight_layout()
    plt.savefig('assets/bone_microstructure.png', facecolor='#2c3e50')
    print("Illustration saved to assets/bone_microstructure.png")

if __name__ == "__main__":
    generate_bone_microstructure()
