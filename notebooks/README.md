"""
notebooks/README.md — Analysis Notebook

The analysis notebook (analysis.ipynb) visualizes training results.

To run after training completes:

  pip install jupyter ipykernel
  jupyter notebook notebooks/analysis.ipynb

Or use the following Python script to generate plots directly:

  python -c "
  import json
  import matplotlib.pyplot as plt
  import matplotlib.patches as mpatches

  # Load results
  with open('results/final_evaluation.json') as f:
      results = json.load(f)

  agents = ['RL Agent', 'PID Baseline', 'Rule-Based']
  pues = [results['rl']['pue'], results['pid']['pue'], results['rule_based']['pue']]
  costs = [results['rl']['energy_cost'], results['pid']['energy_cost'], results['rule_based']['energy_cost']]
  slas = [results['rl']['sla_compliance_pct'], results['pid']['sla_compliance_pct'], results['rule_based']['sla_compliance_pct']]

  fig, axes = plt.subplots(1, 3, figsize=(15, 5))
  fig.suptitle('Control Intelligence — Benchmark Results', fontsize=16, fontweight='bold')

  colors = ['#2ecc71', '#3498db', '#e74c3c']

  axes[0].bar(agents, pues, color=colors)
  axes[0].axhline(y=1.4, color='orange', linestyle='--', label='ASHRAE Target')
  axes[0].set_title('PUE (lower is better)')
  axes[0].set_ylabel('PUE')
  axes[0].legend()

  axes[1].bar(agents, costs, color=colors)
  axes[1].set_title('Energy Cost ₹ (lower is better)')
  axes[1].set_ylabel('₹ per episode')

  axes[2].bar(agents, slas, color=colors)
  axes[2].axhline(y=99.5, color='orange', linestyle='--', label='SLA Target (99.5%)')
  axes[2].set_title('Network SLA Compliance %')
  axes[2].set_ylabel('Compliance %')
  axes[2].legend()

  plt.tight_layout()
  plt.savefig('results/benchmark_comparison.png', dpi=150, bbox_inches='tight')
  print('Plot saved to results/benchmark_comparison.png')
  "
"""
