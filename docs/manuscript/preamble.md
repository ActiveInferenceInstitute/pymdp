# LaTeX preamble

```latex
\usepackage{microtype}
% The pinned renderer inserts ORCID placeholders on image covers.
% Use the regular title page and append the illustration to it instead.
% Keep the seven author names in the order recorded in paper/paper.md.
\author{\sffamily\large\hypersetup{urlcolor=black}
  Conor Heins \quad Beren Millidge \quad Daphne Demekas\\[0.4em]
  \href{https://orcid.org/0000-0001-8326-5044}{Brennan Klein} \quad
  Karl Friston \quad Iain D. Couzin\\[0.4em]
  Alexander Tschantz}
\AddToHook{env/titlepage/end}{%
  \includegraphics[width=0.98\textwidth,height=0.41\textheight,keepaspectratio,alt={An agent selects a control after inferring hidden states. The environment changes state and generates the next observation.}]{../../docs/manuscript/art/cover.png}%
  \par\vfill
}
% Keep the graphical abstract ahead of the numbered sections.
\AddToHook{env/titlepage/after}{%
  \thispagestyle{empty}%
  \vspace*{\fill}%
  \noindent\makebox[\textwidth]{%
    \includegraphics[width=0.99\textwidth,height=0.94\textheight,keepaspectratio,alt={After a signal, the probability of A is 0.80. Holding the state predicts a second signal with probability 0.68. Swapping predicts 0.32.}]{../../docs/manuscript/art/graphical-abstract.png}}%
  \par\vspace*{\fill}\clearpage
}
```
