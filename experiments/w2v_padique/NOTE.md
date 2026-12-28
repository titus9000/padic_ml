# word2vec p-adique : comparaison de paramétrages (jeu jouet)

Note de travail, 28 décembre 2026. Code : `results/w2v_padique/toy.py` ; résultats bruts : `results/w2v_padique/resultats.json`.
Statuts : **mesuré** (calcul fait ici), **hypothèse** (interprétation).

## Cadre

- Score $s_{wc} = \langle v_c, u_w\rangle$ calculé dans $\mathbb{Z}/p^N$ (troncature de $\mathbb{Z}_p$), avec $p=3$, $N=10$, dimension $d=4$.
- $P(w\mid c) \propto p^{-\min(v_p(s_{wc}),N)}$ sur un vocabulaire de $V=30$ mots, en 5 groupes de 6.
- Données : 3000 paires (centre, contexte) pour l'entraînement, 800 pour la validation ; 85 % des contextes sont dans le groupe du centre.
- Perte : NLL moyenne de la cible sur le vocabulaire. Uniforme : $\ln 30 = 3{,}401$. Trois graines.
- Limite : on reste dans $\mathbb{Z}_p$ (valuations $\geq 0$). Les valuations négatives ne sont pas traitées.

## Candidats

| # | Paramétrage | Entraînable par gradient ? | NLL train | NLL val (± écart-type) | $P(\text{cible})$ val |
|---|---|---|---|---|---|
| 0 | Référence réelle (softmax, pas p-adique) | oui | 2,282 | **2,385** (± 0,021) | 0,132 |
| 1 | Gradient direct sur entiers p-adiques | **non** : valuation localement constante | 3,649 (initialisation aléatoire, pas d'entraînement) | — | — |
| 2 | Recherche sans gradient : (1+1)-ES sur les entiers, 60 000 évaluations | non (sans gradient) | 3,012 | 3,124 (± 0,007) | 0,052 |
| 3 | Surrogat tropical : $v(s) \approx \min_i(\alpha_{wi}+\beta_{ci})$, $\alpha,\beta$ réels, puis arrondi et réalisation en entiers | oui (sous-gradient) | 3,144 | 3,197 (± 0,025) | 0,053 |
| 4 | Straight-through : réels ombres arrondis en entiers, gradient du logarithme de $|s|$ réel | oui (STE, biaisé) | 3,589 | 3,636 (± 0,044) | 0,034 |

Uniforme : $\ln 30 = 3{,}401$, $P(\text{cible}) = 0{,}033$.

## Ce qui a été mesuré

1. **Blocage confirmé (candidat 1).** Sur 2000 pas élémentaires ($\pm p^k$ sur une seule coordonnée), 34 % seulement changent la perte, et la médiane de la variation est nulle. La dérivée est nulle presque partout, comme prévu.
2. **Recherche sans gradient (candidat 2).** La perte descend de 3,65 à environ 3,03 en 60 000 évaluations. Passer à 300 000 n'améliore rien (3,026 contre 3,026 sur la graine 0 ; voir `/tmp/sweep.py`), donc la recherche est saturée. Elle reste loin de la référence réelle.
3. **Surrogat tropical (candidat 3).** Il s'entraîne proprement par gradient. Une fois réalisé en entiers p-adiques, il donne une perte proche de la recherche sans gradient. Le surrogat prédit la bonne valuation pour 93 % des couples $(c,w)$. Les 7 % restants viennent des annulations dans la somme, que le min ne voit pas.
4. **Straight-through (candidat 4).** Il est pire que l'uniforme et insensible au pas d'apprentissage (essais à 10, 100 et 1000 : NLL val entre 3,58 et 3,66). Le gradient du logarithme de $|s|$ réel ne suit pas la valuation $p$-adique.

## Recommandation

- **Retenir le surrogat tropical (candidat 3) comme modèle d'entraînement.** C'est le seul candidat entraînable par gradient qui apprend réellement. Il est simple à implémenter, et il dit explicitement où il se trompe (les annulations).
- **Raffiner ensuite par recherche sans gradient (candidat 2) sur la vraie perte p-adique**, en partant du point trouvé par le surrogat. C'est une hypothèse à tester : on n'a pas encore mesuré ce couplage.
- **Écarter le gradient direct et le straight-through** tels quels. Le premier ne bouge pas ; le second apprend dans la mauvaise direction.
- Le gain par rapport à l'uniforme reste modeste (environ 0,2 à 0,3 nat) contre environ 1,0 nat pour le réel. L'écart est à expliquer avant de conclure quoi que ce soit sur l'intérêt p-adique.

## Limites

- Jeu jouet : 30 mots, 3 graines, $p=3$, $N=10$, $d=4$. Pas de Penn Treebank (demande du coordinateur).
- Le surrogat tropical utilise des unités $\varepsilon$ tirées au hasard pour la réalisation. Ce choix n'est pas optimisé.
- Les candidats ne sont pas réglés finement (pas d'apprentissage ou taille de pas balayés, sauf pour le straight-through).
- Hypothèse : le modèle p-adique ne bat pas le réel sur ce jeu. Cela ne dit rien sur de vraies données ultramétriques, qui sont un autre test.
