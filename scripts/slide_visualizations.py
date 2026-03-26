import matplotlib.pyplot as plt

# 1. Bar chart: Probability of reaching each round for a team
rounds = ['R64', 'R32', 'S16', 'E8', 'F4', 'Champ']
probs = [1.0, 0.85, 0.60, 0.35, 0.12, 0.03]  # Example data
plt.figure(figsize=(7,4))
plt.bar(rounds, probs, color='#2a9d8f')
plt.ylabel('Probability')
plt.title('Team X: Probability of Reaching Each Round')
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig('outputs/sample/team_x_round_probs.png')
plt.close()

# 2. Pie chart: Final Four, Champion, Other
labels = ['Final Four', 'Champion', 'Other']
sizes = [12, 3, 85]  # Example percentages
plt.figure(figsize=(4,4))
plt.pie(sizes, labels=labels, autopct='%1.1f%%', colors=['#e9c46a','#e76f51','#264653'])
plt.title('Team X: Final Outcomes')
plt.tight_layout()
plt.savefig('outputs/sample/team_x_final_outcomes.png')
plt.close()
