"""Generate domain-neutral config banks (templates, no business nouns).
Banks use {table}/{dimension}/{measure}/{value} placeholders filled
from the connected catalog at use time.
Usage: python3 tools/generate_config_banks.py [--check]
"""
import itertools, sys
PREFIXES=["","please ","can you tell me ","show me ","i want to know ","could you show ","give me ","tell me "]
SUFFIXES=[""," please","?","??"]
CORES=[("how many rows are in {table}","SELECT COUNT(*) AS total FROM {table}"),
("count of {table} by {dimension}","SELECT {dimension}, COUNT(*) AS count FROM {table} GROUP BY {dimension}"),
("total {measure} by {dimension} in {table}","SELECT {dimension}, SUM({measure}) AS total FROM {table} GROUP BY {dimension}"),
("average {measure} in {table}","SELECT AVG({measure}) AS average FROM {table}"),
("top 5 {dimension} values in {table} by count","SELECT {dimension}, COUNT(*) AS count FROM {table} GROUP BY {dimension} ORDER BY count DESC LIMIT 5"),
("distinct {dimension} values in {table}","SELECT DISTINCT {dimension} FROM {table}")]
def prompt_examples():
 seen,out=set(),[]
 for (q,sql),p,s in itertools.product(CORES,PREFIXES,SUFFIXES):
  qq=(p+q+s).strip()
  if qq not in seen: seen.add(qq); out.append((qq,sql))
 return out
if __name__=="__main__":
 print(f"neutral prompt templates: {len(prompt_examples())}")
