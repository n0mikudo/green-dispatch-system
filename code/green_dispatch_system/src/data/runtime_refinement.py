from __future__ import annotations

import math

from src.core.models import ShipmentPiece, Task


def _split_piece_if_needed(
    piece: ShipmentPiece,
    max_weight: float,
    max_volume: float,
) -> list[ShipmentPiece]:
    part_count = max(
        math.ceil(piece.weight / max_weight),
        math.ceil(piece.volume / max_volume),
        1,
    )
    if part_count == 1:
        return [piece]
    split_pieces = []
    for part_index in range(1, part_count + 1):
        split_pieces.append(
            ShipmentPiece(
                piece_id=f"{piece.piece_id}#R{part_index}",
                raw_order_id=piece.raw_order_id,
                customer_id=piece.customer_id,
                piece_index=part_index,
                piece_count=part_count,
                weight=piece.weight / part_count,
                volume=piece.volume / part_count,
                oversize_split=True,
            )
        )
    return split_pieces


def refine_tasks_for_fleet(
    tasks: dict[str, Task],
    pieces: dict[str, ShipmentPiece],
    max_weight: float = 1500.0,
    max_volume: float = 10.8,
) -> tuple[dict[str, Task], dict[str, ShipmentPiece]]:
    refined_tasks: dict[str, Task] = {}
    refined_pieces: dict[str, ShipmentPiece] = {}

    for task_id in sorted(tasks):
        task = tasks[task_id]
        expanded_pieces: list[ShipmentPiece] = []
        for piece_id in task.piece_ids:
            expanded_pieces.extend(_split_piece_if_needed(pieces[piece_id], max_weight, max_volume))
        for piece in expanded_pieces:
            refined_pieces[piece.piece_id] = piece

        bins: list[list[ShipmentPiece]] = []
        bin_weight: list[float] = []
        bin_volume: list[float] = []
        expanded_pieces.sort(key=lambda piece: max(piece.weight / max_weight, piece.volume / max_volume), reverse=True)
        for piece in expanded_pieces:
            placed = False
            for idx in range(len(bins)):
                if bin_weight[idx] + piece.weight <= max_weight + 1e-9 and bin_volume[idx] + piece.volume <= max_volume + 1e-9:
                    bins[idx].append(piece)
                    bin_weight[idx] += piece.weight
                    bin_volume[idx] += piece.volume
                    placed = True
                    break
            if not placed:
                bins.append([piece])
                bin_weight.append(piece.weight)
                bin_volume.append(piece.volume)

        if len(bins) == 1:
            refined_tasks[task_id] = Task(
                task_id=task.task_id,
                customer_id=task.customer_id,
                piece_ids=tuple(piece.piece_id for piece in bins[0]),
                weight=sum(piece.weight for piece in bins[0]),
                volume=sum(piece.volume for piece in bins[0]),
                tw_start_min=task.tw_start_min,
                tw_end_min=task.tw_end_min,
                service_min=task.service_min,
                is_green=task.is_green,
                source="fleet_refined" if bins[0][0].piece_id != task.piece_ids[0] or len(task.piece_ids) != len(bins[0]) else task.source,
            )
        else:
            for idx, bucket in enumerate(bins, start=1):
                new_task_id = f"{task_id}#F{idx:02d}"
                refined_tasks[new_task_id] = Task(
                    task_id=new_task_id,
                    customer_id=task.customer_id,
                    piece_ids=tuple(piece.piece_id for piece in bucket),
                    weight=sum(piece.weight for piece in bucket),
                    volume=sum(piece.volume for piece in bucket),
                    tw_start_min=task.tw_start_min,
                    tw_end_min=task.tw_end_min,
                    service_min=task.service_min,
                    is_green=task.is_green,
                    source="fleet_refined",
                )

    return refined_tasks, refined_pieces
