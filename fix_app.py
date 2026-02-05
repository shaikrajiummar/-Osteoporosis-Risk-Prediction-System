path = r"c:\Users\shiak\Desktop\osteoporosis risk prediction\main.py"
with open(path, "r", encoding="utf-8") as f:
    lines = f.readlines()

# Truncate strictly before the bad line (460, which is index 459)
# We want to keep 0..458 (which is 459 lines)
lines = lines[:459]

# Append correct execution block
lines.append('\n')
lines.append('if __name__ == "__main__":\n')
lines.append('    main()\n')

with open(path, "w", encoding="utf-8") as f:
    f.writelines(lines)
print("Fixed main.py (aggressive trim).")
