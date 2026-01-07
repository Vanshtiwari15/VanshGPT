def trim(src, dst, max_lines):
    with open(src, "r", encoding="utf-8") as f_in, \
         open(dst, "w", encoding="utf-8") as f_out:
        for i, line in enumerate(f_in):
            if i >= max_lines:
                break
            f_out.write(line)

trim("data/raw/wikitext/wiki.train.raw",
     "data/raw/wikitext/wiki.train.small.raw",
     500_000)