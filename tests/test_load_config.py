from pathlib import Path
from program import load_config, build_vote_windows


def test_load_config_reads_ini(tmp_path):
    p = tmp_path / 'prog.ini'
    p.write_text('[program]\ninput = my_votes.csv\nout = out.csv\nembed_size = 32\nscale = true\nthreshold = 0.75\n')

    args = load_config(str(p))
    assert args.input == 'my_votes.csv'
    assert args.out == 'out.csv'
    assert args.embed_size == 32
    assert args.scale is True
    assert abs(args.threshold - 0.75) < 1e-9


def test_build_vote_windows_for_sliding_window():
    args = type('Args', (), {'vote_start': 1, 'vote_stop': 1500, 'vote_window': 300, 'vote_step': 100})()

    windows = build_vote_windows(args)

    assert windows == [(1, 301), (101, 401), (201, 501), (301, 601), (401, 701), (501, 801), (601, 901), (701, 1001), (801, 1101), (901, 1201), (1001, 1301), (1101, 1401), (1201, 1500)]
