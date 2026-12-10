//! Scratch tool: plays a handful of boards and dumps the full salvo log per
//! game as JSON, one game per line. Input is the same 64-char inner-board
//! format `solve_boards_file` reads, but validation is skipped — this is only
//! ever pointed at boards that tool has already accepted.
//!
//! Run with: `cargo run --release --bin play_games -- <input_file>`

use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader};

use zeeslag::{BoardLayout, Cell, Game, Ship};

const CAP: usize = 30;

fn ships_from_line(line: &str) -> Vec<Ship> {
    let bytes = line.trim().as_bytes();
    let mut grid = [[0u8; 8]; 8];
    for (i, &b) in bytes.iter().take(64).enumerate() {
        grid[i / 8][i % 8] = match b {
            b'2' => 2,
            b'3' => 3,
            b'4' => 4,
            _ => 0,
        };
    }

    let mut visited = [[false; 8]; 8];
    let mut ships = Vec::new();
    for r in 0..8 {
        for c in 0..8 {
            if grid[r][c] == 0 || visited[r][c] {
                continue;
            }
            let value = grid[r][c];
            let mut stack = vec![(r, c)];
            visited[r][c] = true;
            let mut cells = Vec::new();
            while let Some((cr, cc)) = stack.pop() {
                cells.push((cr, cc));
                for (dr, dc) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1)] {
                    let nr = cr as i32 + dr;
                    let nc = cc as i32 + dc;
                    if (0..8).contains(&nr) && (0..8).contains(&nc) {
                        let (nr, nc) = (nr as usize, nc as usize);
                        if !visited[nr][nc] && grid[nr][nc] == value {
                            visited[nr][nc] = true;
                            stack.push((nr, nc));
                        }
                    }
                }
            }
            cells.sort_unstable();
            let name = match value {
                4 => "Battleship",
                3 => "Cruiser",
                _ => "Frigate",
            };
            ships.push(Ship {
                id: 0,
                name: name.to_string(),
                size: value as usize,
                cells: cells.iter().map(|&(r, c)| Cell { row: r + 1, col: c + 1 }).collect(),
                hits: 0,
                sunk: false,
            });
        }
    }
    // Battleship first, then Cruisers, then Frigates — the order the rest of
    // the engine expects, and the order `id` has to follow.
    ships.sort_by_key(|s| std::cmp::Reverse(s.size));
    for (id, ship) in ships.iter_mut().enumerate() {
        ship.id = id;
    }
    ships
}

fn build_board(ships: &[Ship]) -> Vec<Vec<Option<usize>>> {
    let mut board = vec![vec![None; 10]; 10];
    for ship in ships {
        for cell in &ship.cells {
            board[cell.row][cell.col] = Some(ship.id);
        }
    }
    board
}

fn is_resolved(game: &Game) -> bool {
    let v: serde_json::Value = serde_json::from_str(&game.resolution_status_json()).unwrap_or(serde_json::Value::Null);
    v.get("resolved").and_then(|b| b.as_bool()).unwrap_or(false)
}

/// Same drive loop as `solve_boards_file::solve_one`.
fn solve_one(game: &mut Game, cap: usize) -> Option<usize> {
    let mut salvos = 0usize;
    let mut cleared = game.is_won() && is_resolved(game);

    while !cleared {
        if salvos >= cap {
            break;
        }
        let mut parsed: Vec<usize> = Vec::new();
        if game.ai_target_size() <= 1 {
            let _locked = game.update_fsm_and_resolve();
            cleared = game.is_won() && is_resolved(game);
            if cleared {
                break;
            }
            parsed = serde_json::from_str(&game.ai_suggest_disambiguation_refire()).unwrap_or_default();
            if parsed.len() != 3 {
                parsed = serde_json::from_str(&game.ai_suggest_disambiguation_last_resort()).unwrap_or_default();
            }
        }
        if parsed.len() != 3 {
            parsed = serde_json::from_str(&game.ai_suggest()).unwrap_or_default();
        }
        if parsed.len() != 3 {
            break;
        }
        let raw = game.fire(&parsed);
        if raw.contains("\"error\"") {
            break;
        }
        salvos += 1;
        cleared = game.is_won() && is_resolved(game);
    }

    if cleared { Some(salvos) } else { None }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: {} <input_file>", args[0]);
        std::process::exit(1);
    }
    let file = File::open(&args[1]).expect("open input");
    let mut game = Game::new();

    for line in BufReader::new(file).lines() {
        let line = match line {
            Ok(l) if !l.trim().is_empty() => l,
            _ => continue,
        };
        let board_str: String = line.trim().chars().filter(|c| "0234".contains(*c)).take(64).collect();
        if board_str.len() != 64 {
            continue;
        }
        let ships = ships_from_line(&board_str);
        let layout = BoardLayout { board: build_board(&ships), ships };
        let resp = game.load_board_layout_json(&serde_json::to_string(&layout).expect("serialize"));
        if resp.contains("\"error\"") {
            eprintln!("load failed: {resp}");
            continue;
        }
        let salvos = solve_one(&mut game, CAP);
        let ships_json: Vec<serde_json::Value> = layout
            .ships
            .iter()
            .map(|s| {
                serde_json::json!({
                    "name": s.name,
                    "size": s.size,
                    "cells": s.cells.iter().map(|c| [c.row, c.col]).collect::<Vec<_>>(),
                })
            })
            .collect();
        let log: serde_json::Value = serde_json::from_str(&game.log_json()).unwrap_or(serde_json::Value::Null);
        println!(
            "{}",
            serde_json::json!({
                "board": board_str,
                "salvos": salvos,
                "ships": ships_json,
                "log": log,
            })
        );
    }
}
