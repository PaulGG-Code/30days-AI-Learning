"""
Day 30, Exercise 3: Turn a self-assessment into a study plan

You rate yourself on each part of the course. The script should share out your
study hours so that the weakest parts get the most time, and parts that are
already at the target get none.

The script runs as it is, but it gives every topic 0 hours.
"""
# How confident you feel about each part of the course: 1 = lost, 5 = could teach it.
SELF_RATINGS = {
    "Data, training and evaluation (Days 1-7)": 4,
    "Neural networks and CNNs/RNNs (Days 8-9)": 2,
    "Text, embeddings and Transformers (Days 10-14)": 3,
    "LLMs, prompting and fine-tuning (Days 15-19)": 4,
    "Agents and multi-agent systems (Days 20-22)": 2,
    "Ethics, deployment and monitoring (Days 23-28)": 5,
}
HOURS_PER_WEEK = 6
WEEKS = 4
TARGET = 4          # the rating you want to reach everywhere

total_hours = HOURS_PER_WEEK * WEEKS

# TODO 1: for each topic compute its gap: how far the rating is below TARGET
#         (never less than 0). Store the gaps in a dictionary topic -> gap.
gaps = {topic: 0 for topic in SELF_RATINGS}

# TODO 2: give each topic a share of total_hours in proportion to its gap:
#         hours = total_hours * gap / (sum of all gaps). Round to one decimal.
#         If the sum of all gaps is 0, every topic gets 0 hours.
hours = {topic: 0.0 for topic in SELF_RATINGS}

# TODO 3: print the topics from the largest gap to the smallest
#         (hint: sorted(gaps, key=gaps.get, reverse=True)).
print(f"Study plan: {total_hours} hours over {WEEKS} weeks\n")
for topic in SELF_RATINGS:
    print(f"  {hours[topic]:>5.1f} h  {topic}  (rating {SELF_RATINGS[topic]})")

print(f"\nHours planned: {sum(hours.values()):.1f} of {total_hours}")
