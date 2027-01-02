import re
def sentences(text):
    """Pieces as the program cuts them: behind . ! ? : and white space, and at new lines. Code is left out."""
    out=[]; now=''; code=False; last=''
    for line in re.split(r'(\n)',text):
        if line.strip().startswith('```'): code=not code; continue
        if code: continue
        for c in line:
            if now.strip() and (c=='\n' or c.isspace() and last in '.!?:'): out.append(now.strip()); now=''
            now+=c
            if c not in '*_"”»)': last=c
    if now.strip(): out.append(now.strip())
    return [s for s in out if re.search(r'\w',s)]
