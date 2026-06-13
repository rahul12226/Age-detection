"""Unit test for the twist rule — proves the required behaviour independent
of the ML models. Run:  python test_logic.py"""
from hair_gender_model import LongHairGenderClassifier as C

# (age, raw_gender, hair) -> (expected_final, expected_rule_applied)
CASES = [
    # Inside 20-30: hair decides, overriding the face model.
    ((25, "Male",   "long"),  ("Female", True)),   # male face, long hair  -> Female
    ((25, "Female", "short"), ("Male",   True)),   # female face, short    -> Male
    ((22, "Female", "long"),  ("Female", False)),  # agrees with face model
    ((28, "Male",   "short"), ("Male",   False)),  # agrees with face model
    ((20, "Male",   "long"),  ("Female", True)),   # boundary low
    ((30, "Female", "short"), ("Male",   True)),   # boundary high
    # Outside 20-30: real gender wins, hair ignored.
    ((17, "Male",   "long"),  ("Male",   False)),  # teen, long hair -> still Male
    ((19, "Female", "short"), ("Female", False)),  # teen, short hair -> still Female
    ((40, "Female", "short"), ("Female", False)),  # adult, short hair -> still Female
    ((55, "Male",   "long"),  ("Male",   False)),  # senior, long hair -> still Male
]

def main():
    ok = True
    for (age, g, hair), (exp_final, exp_rule) in CASES:
        final, rule, _reason = C._apply_rule(age, g, hair)
        passed = (final == exp_final and rule == exp_rule)
        ok = ok and passed
        flag = "PASS" if passed else "FAIL"
        print(f"[{flag}] age={age:>2} face={g:<6} hair={hair:<5} -> "
              f"{final:<6} (rule={rule})   expected {exp_final}/{exp_rule}")
    print("\nALL PASSED" if ok else "\nSOME FAILED")
    raise SystemExit(0 if ok else 1)

if __name__ == "__main__":
    main()
