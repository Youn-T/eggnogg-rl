# Game Interface 
La Game Interface fait la connection entre le jeu et l'environnement d'entraînement en temps réel.
## Structure de Données
[TODO]
## Addresses Mémoires
### Joueur Gauche 
- Position X : 0x00542200 -> position du joueur par rapport au centre de la map (maxiumum : [à définir], positif vers la [gauche/ droite])
- Position Y : 0x00542204 -> position du joueur par rapport au centre de la map (maxiumum : [à définir], positif vers le [haut/ bas])
- Vie : 0x00542276 -> vie sur 100 du joueur (type : BYTE)
- Attaque : 0x0054225C -> vaut 1 si le joueur est entrain d'attaquer, 0 sinon
- Glisse : 0x005421EE -> vaut 1 si le joueur est entrain de glisser, 0 sinon
- A une Épée : 0x005421ED -> vaut 1 si le joueur a une épée en main, 0 sinon

a_direction = 0x00541E0C;
a_PlayerRightPosX = 0x0054235C;
a_PlayerLeftPosX = 0x00542200;
a_PlayerRightJump = 0x005423E4;
a_PlayerLeftJump = 0x00542288;
a_LeftHasSword = 0x005421ED; #(byte)
a_RightHasSword = 0x00542349; #(byte)
a_PlayerRightLife = 0x005423D2; # (byte) 100 is full life . when killed often 0, but sometimes 233
a_PlayerLeftLife = 0x00542276; # (byte) 100 is full life . when killed often 0, but sometimes 233
a_PlayerLeftPosY = 0x00542204;
a_PlayerLeftSwordPosY = 0x0054223C;
a_PlayerRightPosY = 0x00542360; # sword minus y position . Approx. 5 pixel up and down
a_PlayerRightSwordPosY = 0x00542390;
a_PlayerLeftAttack = 0x0054225C;
a_PlayerRightAttack = 0x005423B8;
a_PlayerRightSliding = 0x0054234A; #0 not 1 yes
a_PlayerLeftSliding = 0x005421EE;
