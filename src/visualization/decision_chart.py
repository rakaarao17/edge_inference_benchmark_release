"""
Decision flowchart for "When to use what" recommendation.
"""

import logging
from typing import Dict, Optional

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

logger = logging.getLogger(__name__)


def create_decision_flowchart(
    save_path: Optional[str] = None,
    figsize: tuple = (14, 10),
    title: str = "When to Use Which Model?"
) -> plt.Figure:
    """
    Create a decision flowchart for model selection.
    
    This is a visual guide that answers:
    - Given constraints, which model should I use?
    
    Args:
        save_path: Path to save figure
        figsize: Figure size
        title: Plot title
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 10)
    ax.axis('off')
    
    # Colors
    colors = {
        'question': '#3498db',   # Blue
        'yes': '#2ecc71',        # Green
        'no': '#e74c3c',         # Red
        'recommendation': '#f39c12',  # Orange
        'neutral': '#95a5a6'     # Gray
    }
    
    # Box style
    def add_box(x, y, width, height, text, color, fontsize=10):
        box = FancyBboxPatch(
            (x - width/2, y - height/2),
            width, height,
            boxstyle="round,pad=0.05,rounding_size=0.2",
            facecolor=color,
            edgecolor='white',
            linewidth=2
        )
        ax.add_patch(box)
        ax.text(x, y, text, ha='center', va='center', fontsize=fontsize,
                color='white', fontweight='bold', wrap=True)
    
    def add_arrow(x1, y1, x2, y2, label="", color='gray'):
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="->", color=color, lw=2)
        )
        if label:
            mid_x = (x1 + x2) / 2
            mid_y = (y1 + y2) / 2
            ax.text(mid_x, mid_y + 0.15, label, ha='center', fontsize=9, 
                   color=color, fontweight='bold')
    
    # Start
    add_box(7, 9, 4, 0.8, "🎯 START: Model Selection", colors['neutral'], fontsize=11)
    add_arrow(7, 8.6, 7, 8)
    
    # Q1: VRAM constraint
    add_box(7, 7.5, 4, 0.8, "Do you have GPU with ≥4GB VRAM?", colors['question'])
    add_arrow(7, 7.1, 4, 6.5, "NO", colors['no'])
    add_arrow(7, 7.1, 10, 6.5, "YES", colors['yes'])
    
    # No GPU path
    add_box(4, 6, 3, 0.7, "Is data available for training?", colors['question'], fontsize=9)
    add_arrow(4, 5.65, 2.5, 5, "NO", colors['no'])
    add_arrow(4, 5.65, 5.5, 5, "YES", colors['yes'])
    
    # Recommendations for no GPU
    add_box(2.5, 4.3, 2.5, 0.8, "⚠️ Limited options\nUse Chronos-Tiny\non CPU", colors['no'], fontsize=8)
    add_box(5.5, 4.3, 2.5, 0.8, "✅ XGBoost\nBest accuracy\n+speed on CPU", colors['recommendation'], fontsize=8)
    
    # Q2: Latency requirement (GPU path)
    add_box(10, 6, 3, 0.7, "Is <100ms latency critical?", colors['question'], fontsize=9)
    add_arrow(10, 5.65, 8.5, 5, "YES", colors['yes'])
    add_arrow(10, 5.65, 11.5, 5, "NO", colors['no'])
    
    # Fast path
    add_box(8.5, 4.3, 2.5, 0.8, "Do you have\ntraining data?", colors['question'], fontsize=9)
    add_arrow(8.5, 3.9, 7.5, 3.2, "NO", colors['no'])
    add_arrow(8.5, 3.9, 9.5, 3.2, "YES", colors['yes'])
    
    add_box(7.5, 2.5, 2.2, 0.8, "✅ Chronos-Tiny\nFast zero-shot", colors['recommendation'], fontsize=8)
    add_box(9.5, 2.5, 2.2, 0.8, "✅ XGBoost\nFastest + accurate", colors['recommendation'], fontsize=8)
    
    # Slow path (accuracy priority)
    add_box(11.5, 4.3, 2.5, 0.8, "Is maximum accuracy\nthe priority?", colors['question'], fontsize=9)
    add_arrow(11.5, 3.9, 10.5, 3.2, "NO", colors['no'])
    add_arrow(11.5, 3.9, 12.5, 3.2, "YES", colors['yes'])
    
    add_box(10.5, 2.5, 2.2, 0.8, "✅ Chronos-Mini\nBalanced choice", colors['recommendation'], fontsize=8)
    add_box(12.5, 2.5, 2.2, 0.8, "✅ TimesFM (4-bit)\nBest accuracy", colors['recommendation'], fontsize=8)
    
    # Legend
    legend_items = [
        (colors['question'], 'Decision Point'),
        (colors['recommendation'], 'Recommendation'),
        (colors['yes'], 'Yes Path'),
        (colors['no'], 'No Path')
    ]
    
    for i, (color, label) in enumerate(legend_items):
        ax.add_patch(plt.Rectangle((0.5, 1.2 - i*0.4), 0.3, 0.25, 
                                    facecolor=color, edgecolor='white'))
        ax.text(1.0, 1.32 - i*0.4, label, va='center', fontsize=9)
    
    # Title
    ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
    
    # Summary box
    summary_text = """
    Quick Guide:
    • No GPU → XGBoost (if training data) or Chronos-Tiny (CPU)
    • Fast + GPU → XGBoost (trained) or Chronos-Tiny (zero-shot)  
    • Balanced → Chronos-Mini
    • Max Accuracy → TimesFM with 4-bit quantization
    """
    ax.text(7, 0.8, summary_text.strip(), ha='center', va='center', fontsize=9,
           bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        logger.info(f"Saved decision flowchart to {save_path}")
    
    return fig


def create_simple_recommendation_table(
    save_path: Optional[str] = None,
    figsize: tuple = (10, 6)
) -> plt.Figure:
    """
    Create a simple recommendation table as a figure.
    
    Args:
        save_path: Path to save figure
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    ax.axis('off')
    
    # Table data
    columns = ['Scenario', 'Best Choice', 'Alternative', 'Avoid']
    data = [
        ['No GPU', 'XGBoost', 'Chronos-Tiny (CPU)', 'TimesFM'],
        ['<6GB VRAM', 'Chronos-Mini', 'Moirai-Small', 'TimesFM (FP16)'],
        ['Latency <50ms', 'XGBoost', 'Chronos-Tiny', 'TimesFM'],
        ['Zero-shot needed', 'Chronos-Mini', 'TimesFM (4-bit)', 'XGBoost'],
        ['Max accuracy', 'TimesFM (4-bit)', 'Chronos-Small', 'ARIMA'],
        ['Cold-start', 'Chronos-Mini', 'Moirai-Small', 'XGBoost'],
    ]
    
    # Colors
    colors = [
        ['#f0f0f0', '#2ecc71', '#f39c12', '#e74c3c'],  # Header
    ]
    for _ in data:
        colors.append(['#f8f8f8', '#d5f5e3', '#fef9e7', '#fdedec'])
    
    table = ax.table(
        cellText=data,
        colLabels=columns,
        cellLoc='center',
        loc='center',
        cellColours=colors[1:],
        colColours=colors[0]
    )
    
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)
    
    # Style header
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_text_props(fontweight='bold')
    
    ax.set_title("Model Selection Quick Reference", fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        logger.info(f"Saved recommendation table to {save_path}")
    
    return fig


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Test flowchart
    fig1 = create_decision_flowchart()
    
    # Test table
    fig2 = create_simple_recommendation_table()
    
    plt.show()
