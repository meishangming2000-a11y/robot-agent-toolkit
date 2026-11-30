"""Send one explicitly selected action to a waiting private simulation actor."""

import argparse
import json
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episode', type=Path)
    parser.add_argument('--sequence', type=int, required=True)
    parser.add_argument('--action', required=True)
    args = parser.parse_args()
    pointer = args.episode/'actor/current.json'
    current = json.loads(pointer.read_text(encoding='utf8'))
    if current['status'] != 'waiting' or current['sequence'] != args.sequence:
        raise RuntimeError('Actor is not waiting at the selected sequence')
    path = Path(current['reply_path'])
    if path.exists():
        raise FileExistsError(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps({'request_id': current['request_id'],
        'action': json.loads(args.action)}, allow_nan=False), encoding='utf8')
    temporary.replace(path)
    deadline = time.monotonic()+10
    while time.monotonic() < deadline:
        latest = json.loads(pointer.read_text(encoding='utf8'))
        if latest['sequence'] > args.sequence:
            request = json.loads(Path(latest['request_path']).read_text(encoding='utf8'))
            obs = request['observation']
            print(json.dumps({'sequence': latest['sequence'], 'time_s': obs['time_s'],
                'palm': obs['robot']['palm_position_m'], 'tool': obs['tool'],
                'contacts': obs['contacts'], 'images': request['images']}, ensure_ascii=True))
            return
        time.sleep(.1)
    print(json.dumps({'reply_sent': args.sequence, 'latest': latest['status']}))


if __name__ == '__main__':
    main()
