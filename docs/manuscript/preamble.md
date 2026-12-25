# PDF typesetting

Sections, equations, figures, tables and formal statements use native counters.

```latex
\usepackage{graphicx}
\usepackage{needspace}
\usepackage{titlesec}
\usepackage{amssymb}
\usepackage{float}
\floatplacement{figure}{H}
\setmainfont{texgyrepagella-regular.otf}[
  BoldFont=texgyrepagella-bold.otf, ItalicFont=texgyrepagella-italic.otf,
  BoldItalicFont=texgyrepagella-bolditalic.otf]
\setsansfont{texgyreheros-regular.otf}[
  BoldFont=texgyreheros-bold.otf, ItalicFont=texgyreheros-italic.otf,
  BoldItalicFont=texgyreheros-bolditalic.otf]
\setmathfont{texgyrepagella-math.otf}
\definecolor{TheoryInk}{HTML}{242424}
\titleformat{\section}{\Large\sffamily\bfseries\color{TheoryInk}}{\thesection}{1em}{}
\titleformat{\subsection}{\large\sffamily\bfseries\color{TheoryInk}}{\thesubsection}{1em}{}
\hypersetup{colorlinks=true,linkcolor=red,citecolor=red,urlcolor=red}
\usepackage{etoolbox}
\AtBeginEnvironment{longtable}{\footnotesize}
\pretocmd{\section}{\needspace{9\baselineskip}}{}{}
```
