import Searle.Examples.EvidenceComparison

open Searle.Square (Location)
open Searle.EvidenceComparison (results)

def locationName : Location → String
  | .north => "north"
  | .east => "east"
  | .south => "south"
  | .west => "west"

def main : IO Unit := do
  IO.println "| Evidence | Full maps | p0 | p1 | p2 | p3 |"
  IO.println "| --- | ---: | --- | --- | --- | --- |"
  for (name, count, possible) in results do
    let cells := possible.map fun locations => String.intercalate ", " (locations.map locationName)
    IO.println ("| " ++ String.intercalate " | " (name :: toString count :: cells) ++ " |")
