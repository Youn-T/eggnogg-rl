# EGGNOGG RL
A rainforcment learning bot for eggnogg+.

### Provisional Project Structure
```
eggnogg-rl/
├── docs/
│   └── specs/
│       ├── environment_spec.md
│       └── dataset_spec.md  
├── recorder/                   
│   ├── Cargo.toml / CMakeLists.txt
│   ├── src/
│   └── README.md          
├── src/
│   ├── game_interface/
│   ├── envs/
│   │   ├── eggnogg_env.py
│   │   └── replay_env.py  
│   └── agents/
│       ├── train_ppo.py
│       └── train_bc.py           
└── data/                         
    ├── raw/                      
    └── processed/                
```
