#!/usr/bin/env python3
"""Build a corrected Surface Evolver TORUS_FILLED datafile from the validated dominant grid-96 quotient.

The source NPZ is read-only. Unique edges, integer wrap vectors, and signed facet-edge
cycles are constructed in SQLite. A preflight report is always written. The .fe file is
written only when every edge has exactly two opposite facet incidences and no wrap conflicts.
"""
import argparse, hashlib, json, sqlite3, subprocess, sys, time
from pathlib import Path
import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def wrap_symbols(shift):
    symbols = []
    for value in shift:
        value = int(value)
        if value == 0:
            symbols.append('*')
        elif value == 1:
            symbols.append('+')
        elif value == -1:
            symbols.append('-')
        else:
            raise ValueError(f'unsupported wrap shift {shift.tolist()}')
    return ' '.join(symbols)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mesh', type=Path, required=True)
    parser.add_argument('--prepared-input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--target-fraction', type=float, default=0.6382176308208366)
    parser.add_argument('--write-fe', action='store_true')
    parser.add_argument('--batch-faces', type=int, default=100000)
    args = parser.parse_args()

    for path in (args.mesh, args.prepared_input):
        if not path.is_file():
            parser.error(f'missing file: {path}')
    if args.output.exists():
        parser.error('output exists; use a timestamped directory')
    if not 0.0 < args.target_fraction < 1.0:
        parser.error('--target-fraction must lie in (0,1)')
    args.output.mkdir(parents=True)
    started = time.time()

    mesh = np.load(args.mesh, allow_pickle=False)
    vf = np.asarray(mesh['vertices_fractional'], dtype=np.float64)
    vc = np.asarray(mesh['vertices_cartesian'], dtype=np.float64)
    faces = np.asarray(mesh['faces'], dtype=np.int64)
    box = np.asarray(mesh['box_matrix_rows'], dtype=np.float64)
    prepared = np.load(args.prepared_input, allow_pickle=False)
    cell_volume = float(abs(np.linalg.det(box)))
    solid_target = args.target_fraction * cell_volume
    void_target = (1.0 - args.target_fraction) * cell_volume

    database = args.output / 'se_topology.sqlite'
    connection = sqlite3.connect(str(database))
    connection.execute('PRAGMA journal_mode=OFF')
    connection.execute('PRAGMA synchronous=OFF')
    connection.execute('PRAGMA temp_store=FILE')
    connection.execute('''CREATE TABLE incidence(
        a INTEGER NOT NULL,b INTEGER NOT NULL,face INTEGER NOT NULL,
        direction INTEGER NOT NULL,sx INTEGER NOT NULL,sy INTEGER NOT NULL,sz INTEGER NOT NULL,
        local_order INTEGER NOT NULL,PRIMARY KEY(a,b,face)) WITHOUT ROWID''')

    for start in range(0, len(faces), args.batch_faces):
        rows = []
        block = faces[start:min(start + args.batch_faces, len(faces))]
        for local_face, triangle in enumerate(block):
            face_id = start + local_face
            directed = ((int(triangle[0]), int(triangle[1])),
                        (int(triangle[1]), int(triangle[2])),
                        (int(triangle[2]), int(triangle[0])))
            for local_order, (first, second) in enumerate(directed):
                directed_shift = (-np.rint(vf[second] - vf[first])).astype(np.int64)
                if first < second:
                    a, b = first, second
                    direction = 1
                    canonical_shift = directed_shift
                else:
                    a, b = second, first
                    direction = -1
                    canonical_shift = -directed_shift
                if np.any(np.abs(canonical_shift) > 1):
                    raise RuntimeError(f'edge wrap exceeds one period: {canonical_shift.tolist()}')
                rows.append((a, b, face_id, direction,
                             int(canonical_shift[0]), int(canonical_shift[1]),
                             int(canonical_shift[2]), local_order))
        connection.executemany('INSERT INTO incidence VALUES(?,?,?,?,?,?,?,?)', rows)
        connection.commit()

    edge_count = connection.execute('SELECT COUNT(*) FROM (SELECT a,b FROM incidence GROUP BY a,b)').fetchone()[0]
    bad_incidence = connection.execute('SELECT COUNT(*) FROM (SELECT a,b,COUNT(*) n FROM incidence GROUP BY a,b HAVING n<>2)').fetchone()[0]
    orientation_conflicts = connection.execute('SELECT COUNT(*) FROM (SELECT a,b,SUM(direction) s FROM incidence GROUP BY a,b HAVING s<>0)').fetchone()[0]
    wrap_conflicts = connection.execute('''SELECT COUNT(*) FROM (
        SELECT a,b,COUNT(DISTINCT printf('%d,%d,%d',sx,sy,sz)) c
        FROM incidence GROUP BY a,b HAVING c<>1)''').fetchone()[0]

    # Stable edge IDs in lexicographic endpoint order.
    connection.execute('''CREATE TABLE edges(
        edge_id INTEGER PRIMARY KEY,a INTEGER,b INTEGER,sx INTEGER,sy INTEGER,sz INTEGER,
        UNIQUE(a,b))''')
    connection.execute('''INSERT INTO edges(edge_id,a,b,sx,sy,sz)
        SELECT ROW_NUMBER() OVER (ORDER BY a,b),a,b,MIN(sx),MIN(sy),MIN(sz)
        FROM incidence GROUP BY a,b ORDER BY a,b''')
    connection.commit()

    histogram = {}
    for sx, sy, sz, count in connection.execute('SELECT sx,sy,sz,COUNT(*) FROM edges GROUP BY sx,sy,sz ORDER BY sx,sy,sz'):
        histogram[f'{sx},{sy},{sz}'] = int(count)

    estimated_bytes = int(len(vf) * 60 + edge_count * 46 + len(faces) * 44 + 4096)
    preflight_pass = bool(bad_incidence == 0 and orientation_conflicts == 0 and wrap_conflicts == 0)
    report = {
        'schema': 'p6-grid96-se-datafile-preflight-v2',
        'mesh': str(args.mesh.resolve()),
        'mesh_sha256': sha256(args.mesh),
        'prepared_input': str(args.prepared_input.resolve()),
        'prepared_input_sha256': sha256(args.prepared_input),
        'vertices': int(len(vf)),
        'edges': int(edge_count),
        'faces': int(len(faces)),
        'bad_edge_incidence': int(bad_incidence),
        'orientation_conflicts': int(orientation_conflicts),
        'wrap_conflicts': int(wrap_conflicts),
        'wrap_histogram': histogram,
        'box_matrix_rows': box.tolist(),
        'cell_volume': cell_volume,
        'target_fraction': float(args.target_fraction),
        'solid_target_volume': solid_target,
        'void_target_volume': void_target,
        'estimated_fe_bytes': estimated_bytes,
        'preflight_pass': preflight_pass,
        'fe_requested': bool(args.write_fe),
        'coordinate_system': 'Cartesian vertex coordinates with PERIODS equal to box row vectors',
        'body_assignment': 'facet attributes BACKBODY 1 FRONTBODY 2; body lines contain only targets',
        'surface_evolver_run_authorized': False,
        'command': subprocess.list2cmdline(sys.argv)
    }

    output_fe = args.output / 'mrj_idx0000_grid096_dominant.fe'
    if args.write_fe:
        if not preflight_pass:
            raise RuntimeError('SE preflight failed; refusing to write datafile')
        with output_fe.open('w', encoding='ascii', newline='\r\n', buffering=8 << 20) as stream:
            stream.write('// P6 MRJ idx0000 grid-96 dominant periodic sphere-union interface\n')
            stream.write('SPACE_DIMENSION 3\nSURFACE_DIMENSION 2\nTORUS_FILLED\n\nPERIODS\n')
            for row in box:
                stream.write(' '.join(f'{value:.17g}' for value in row) + '\n')
            stream.write('\nVERTICES\n')
            for index, vertex in enumerate(vc, start=1):
                stream.write(f"{index} {vertex[0]:.17g} {vertex[1]:.17g} {vertex[2]:.17g}\n")
            stream.write('\nEDGES\n')
            for edge_id, a, b, sx, sy, sz in connection.execute('SELECT edge_id,a,b,sx,sy,sz FROM edges ORDER BY edge_id'):
                shift = np.array([sx, sy, sz], dtype=np.int64)
                stream.write(f'{edge_id} {a + 1} {b + 1} {wrap_symbols(shift)}\n')
            stream.write('\nFACES\n')
            face_query = '''SELECT i.face,i.local_order,e.edge_id,i.direction
                            FROM incidence i JOIN edges e ON i.a=e.a AND i.b=e.b
                            ORDER BY i.face,i.local_order'''
            current_face = -1
            signed_edges = []
            for face_id, local_order, edge_id, direction in connection.execute(face_query):
                if face_id != current_face:
                    if current_face >= 0:
                        stream.write(f'{current_face + 1} ' + ' '.join(str(value) for value in signed_edges) + ' BACKBODY 1 FRONTBODY 2\n')
                    current_face = face_id
                    signed_edges = []
                signed_edges.append(int(edge_id) if direction > 0 else -int(edge_id))
            if current_face >= 0:
                stream.write(f'{current_face + 1} ' + ' '.join(str(value) for value in signed_edges) + ' BACKBODY 1 FRONTBODY 2\n')
            stream.write('\nBODIES\n')
            # Facet BACKBODY/FRONTBODY attributes define body membership scalably.
            stream.write(f'1 VOLUME {solid_target:.17g}\n')
            stream.write(f'2 VOLUME {void_target:.17g}\n')
            stream.write('\nREAD\n')
            stream.write('p6_report := { printf "P6_ENERGY %.17g\\n",total_energy; printf "P6_BODY1_VOLUME %.17g\\n",body[1].volume; printf "P6_BODY1_TARGET %.17g\\n",body[1].target; printf "P6_BODY2_VOLUME %.17g\\n",body[2].volume; printf "P6_BODY2_TARGET %.17g\\n",body[2].target; }\n')
        report.update({'fe_file': output_fe.name, 'fe_sha256': sha256(output_fe),
                       'fe_bytes': output_fe.stat().st_size})
    connection.close()
    report['elapsed_seconds'] = time.time() - started
    report_path = args.output / 'se_datafile_preflight.json'
    report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
