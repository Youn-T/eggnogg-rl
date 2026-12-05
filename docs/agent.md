# Agent
Ce fichier spécifie les propriétés communes aux deux agents utilisés dans le projet, telles que leurs entrées, leurs sorties et la structure du réseau. Pour plus d'informations spécifique à l'un des agents merci de se référer à [PPO](./agents/ppo.md) et [Pretrained](./agents/pretrained.md).
## Vecteur d'entrée  
Le vecteur d'entrée est passé à chaque frame à l'agent, il est formaté et normalisé par l'environnement et comprends $11 \times 2 + 4 + 4 = 30$ valeurs

### Informations relatives aux joueurs (x 2)
- **Position x** : position x par rapport au centre de la map, normalisée entre [-1, 1]
- **Position y** : position y par rapport au centre de la map, normalisée entre [-1, 1]
- **Vie** : vie du joueur normalisée entre [0, 1]
- **A une épée** : valeur binaire ( {0, 1} ) précisant si le joueur porte une épée
- **Saute** : valeur binaire ( {0, 1} ) précisant si le joueur porte une épée
- **Glisse** : valeur binaire ( {0, 1} ) précisant si le joueur est entrain de glisser
- **Attaque** : valeur binaire ( {0, 1} ) précisant si le joueur set entrain d'attaquer
- **Vélocité x** : vitesse sur l'axe x du joueur normalisée entre [-1, 1]
- **Vélocité y** : vitesse sur l'axe y du joueur normalisée entre [-1, 1]
- **Hauteur de l'épée** : si l'épée du joueur est en haut (1), en bas (-1) ou au milieu (0), le jeu gérant cette valeur de manière continue elle est comprise dans [-1, 1]
- **Direction du regard** : si le joueur regarde à droite ou à gauche, cette valeur appartient à {-1, 1}

### Informations relatives à la partie
- **Ecart x** : distance entre les positions x normaliséesdes deux joueurs, valeur comprise dans [-1, 1]
- **Ecart y** : distance entre les positions y normaliséesdes deux joueurs, valeur comprise dans [-1, 1]
- **Salle** : indice de la salle compris dans ⟦-5, 5⟧, a le signe du sens de progression de l'agent
- **Peut avancer** : indique à l'agent si il a le droit de changer de salle (note : à inclure uniquement si la variable est disponible)

### Informations des frames précédentes
**Vecteur de Sortie précédent** : les inputs de la frame n-1 pour permettre à l'agent de comprendre ce qu'il est entrain d'exéctuer. 
> [!NOTE]
> Pour le moment nous n'utiliserons pas de frame stack afin d'éviter se surcharger le réseau et car la plupart des informations sont déjà présentes dans le vecteur d'entrée de la frame en cours. Cependant si le réseau peine à effectuer des actions consistantes on pourra ajouter des frames précédentes de contexte.

## Vecteur de Sortie
- **Déplacement gauche droite** : une valeur dans { -1, 0, 1 } correspondant à un input maintenu jusqu'à la prochaine frame, le signe détermine la direction
- **Saut** : une valeur binaire ( {0, 1} ) correspondant à un appui sur la touche de saut
- **Attaque** : une valeur binaire ( {0, 1} ) correspondant à un appui sur la touche d'attaque
- **Déplacement Y** : une valeur dans { -1, 0, 1 } correspondant à un input des touches verticales maintenu jusqu'à la prochaine frame, le signe détermine la direction

## Symmétrie 
L'agent est toujours entraîné du point de vue du joueur de gauche, la map étant symmétrique cela ne pose pas de problèmes. L'environnement doit se charger de flip les infos du jeu si le joueur se trouve à droite.  
 
