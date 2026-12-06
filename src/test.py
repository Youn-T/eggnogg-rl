import game_interface.game_interface as gi
import time
gi.init_game_interface()

while True:
    snapshot = gi.fetch_game_snapshot()
    print(snapshot)
    # sword_list = gi.fetch_sword_list()
    # print(sword_list)
    print('---\n\n')
    time.sleep(0.1)
