"""
Day 23, Exercise 3: Measure selection rates per group

A company used a model to decide which job applicants get an interview.
Each applicant belongs to group "X" or group "Y". The lists below hold, for
20 applicants, their group and the model's decision (1 = interview, 0 = no).

Your job:
  1. Finish `selection_rate` so it returns the fraction of a group's
     applicants who were selected.
  2. Compute the disparate impact ratio: the lower rate divided by the
     higher rate. A common rule of thumb flags ratios below 0.80.
"""

groups    = ["X", "X", "Y", "X", "Y", "Y", "X", "Y", "X", "Y",
             "X", "Y", "X", "X", "Y", "Y", "X", "Y", "X", "Y"]
decisions = [1,   1,   0,   1,   0,   1,   0,   0,   1,   0,
             1,   0,   1,   0,   0,   1,   1,   0,   1,   0]


def selection_rate(group):
    """Fraction of applicants in `group` whose decision is 1."""
    # TODO: collect the decisions that belong to `group` and return their mean.
    # Hint: zip(groups, decisions) gives you (group, decision) pairs.
    return 0.0


rate_x = selection_rate("X")
rate_y = selection_rate("Y")

# TODO: replace 0.0 with the lower rate divided by the higher rate.
# (Until selection_rate is written both rates are 0, so leave this for last.)
ratio = 0.0

print(f"Selection rate, group X: {rate_x:.2f}")
print(f"Selection rate, group Y: {rate_y:.2f}")
print(f"Disparate impact ratio:  {ratio:.2f}")
print("Flag for review" if ratio < 0.80 else "Within the 0.80 rule of thumb")
