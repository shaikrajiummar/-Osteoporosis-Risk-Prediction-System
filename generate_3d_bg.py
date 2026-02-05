import matplotlib.pyplot as plt
import numpy as np
import os

def generate_background():
    if not os.path.exists("assets"):
        os.makedirs("assets")

    # High res figure
    fig = plt.figure(figsize=(16, 9))
    ax = fig.add_axes([0, 0, 1, 1])
    
    # Gradient background
    ax.set_facecolor('#f0f4f8')
    
    # Generate random bubbles/molecules
    np.random.seed(101)
    N = 100
    x = np.random.rand(N)
    y = np.random.rand(N)
    colors = np.random.rand(N)
    area = (30 * np.random.rand(N))**2  # 0 to 15 point radii

    # Soft blue/medical colors
    ax.scatter(x, y, s=area, c='#3498db', alpha=0.1, edgecolors='none')
    
    # Add some "connective tissue" lines
    for i in range(20):
        p1 = np.random.randint(0, N)
        p2 = np.random.randint(0, N)
        ax.plot([x[p1], x[p2]], [y[p1], y[p2]], c='#2980b9', alpha=0.05, linewidth=0.5)

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    
    plt.savefig('assets/background_3d.png', dpi=100, facecolor='#f0f4f8')
    print("Background saved to assets/background_3d.png")

if __name__ == "__main__":
    generate_background()
