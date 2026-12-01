-- An imported constructor of a parameterless type keeps its declared field
-- types in a whole-program build: `Path mempty` picks ShortByteString's
-- `mempty`, and `a <> b` on fields bound by a `Path` pattern its `<>`
-- (filepath's OsPath `joinPath = foldr (</>) (PosixString mempty)`).
module Main where

import qualified Data.ByteString.Short as SBS
import Path

joinAll :: [Path] -> Path
joinAll = foldr (\(Path a) (Path b) -> Path (a <> b)) (Path mempty)

segLen :: Seg -> Int
segLen (Seg ns _) = length (ns <> mempty)

main :: IO ()
main = do
  print (SBS.length (getPath (Path mempty)))
  print (SBS.unpack (getPath (joinAll [Path (SBS.pack [1, 2]), Path (SBS.pack [3])])))
  print (segLen (Seg [1, 2, 3] True), segLen (Seg mempty False))
