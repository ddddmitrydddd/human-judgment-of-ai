"""Conservative prompt-only coding cue classifier v1.
Categories are observable lexical proxies, not latent task intent labels.
Rules written before fresh review and outcome reruns.
"""
import re
SYNTAX=re.compile(r'(?im)(?:^\s*(?:import\s+\w+|from\s+\w+\s+import|def\s+\w+\s*\(|class\s+\w+\s*[:({]|#include\s*[<"]|SELECT\s+.+\s+FROM\s+|(?:npm|pip|git|sudo|docker|kubectl)\s+\w+)|\bdef\s+\w+\s*\([^\n]*?\)\s*:|<!DOCTYPE\s+html|<html\b|\b(?:const|let|var)\s+\w+\s*=|\bfunction\s+\w+\s*\(|\b(?:public|private|static)\s+(?:void|int|class|String)\b|\b(?:Traceback \(most recent call last\)|SyntaxError:|TypeError:|NullPointerException)\b)')
CODE=re.compile(r'(?i)\b(?:code|coding|programming|program|script|syntax|pseudocode|regex|regular expression|source code|compiler|debug(?:ger|ging)?|stack trace|query|command(?:[- ]line)?|shell|algorithm|function|method|class)\b')
LANG=re.compile(r'(?i)(?:\b(?:python|pyspark|javascript|typescript|java|kotlin|rust|golang|ruby|php|perl|matlab|sql|powershell|bash|swift|html|css|latex|tikz|graphviz|arduino|leetcode|scala|haskell|terraform|jinja|react|django|flask|node\.js|csharp)\b|(?<!\w)c(?:\+\+|#)(?!\w))')
ACTION=re.compile(r'(?i)\b(?:write|create|implement|generate|build|develop|convert|translate|fix|debug|refactor|optimi[sz]e|simplify|modify|update|change|explain|show|use|run|execute|install|uninstall|solve|return|calculate|extract|combine|sort|add|make|how|why|what|error|issue|help|equivalent)\b')
STRONG=re.compile(r'(?i)\b(?:write|generate|implement|debug|fix|refactor|convert|modify|optimi[sz]e|explain|show|give|provide|create|run|execute)\b.{0,65}\b(?:code|script|program(?:ming)?|regex|pseudocode|sql query|shell command|command[- ]line|function definition)\b|\b(?:code|script|programming|regex|pseudocode|sql query)\s+(?:to|for|that|which)\b',re.S)
TECH=re.compile(r'(?i)\b(?:software|computer|programming|app|application|server|database|api|framework|library|package|module|network|linux|ubuntu|windows|docker|kubernetes|github|git|excel|spreadsheet|machine learning|deep learning|model training|neural network|dataframe|blockchain|smart contract|web(?:site|page)|browser|plugin|firmware|configuration|terminal|command|computer vision|gpu|cybersecurity|security analyst|operating system|file format|json|xml|csv|svg|ai model|large language model|llm|chatbot|data science)\b')
# Strict explicit technical cue, ambiguous broad cues, residual no detected cue.
def prompt_task(p):
    if SYNTAX.search(p) or STRONG.search(p) or (LANG.search(p) and ACTION.search(p)):
        return 'explicit_code_cue'
    if LANG.search(p) or TECH.search(p) or CODE.search(p) or '```' in p:
        return 'ambiguous_technical'
    return 'no_code_cue'
# Exploratory requested-output markers, non-exclusive. Not a validated taxonomy.
INTENTS={
 'explain':re.compile(r'(?i)\b(?:explain|describe|why|how does|what is|what are|teach|difference between)\b'),
 'produce':re.compile(r'(?i)\b(?:write|draft|compose|generate|create|design|build|make|invent)\b'),
 'transform':re.compile(r'(?i)\b(?:rewrite|rephrase|translate|summari[sz]e|edit|correct|convert|simplify|improve|revise|polish)\b'),
 'solve':re.compile(r'(?i)\b(?:solve|calculate|compute|determine|prove|find the|how (?:many|much)|which is (?:larger|greater|smaller|bigger))\b'),
 'evaluate':re.compile(r'(?i)\b(?:compare|rank|recommend|evaluate|assess|critique|which is best|what do you think|pros and cons)\b'),
}
def intent_cues(p):
    return tuple(k for k,v in INTENTS.items() if v.search(p))
