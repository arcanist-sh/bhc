module Main where
import Data.List (sortOn)
go :: Maybe String -> [Either Int String] -> [Either Int String]
go mode bs = case mode of
  Nothing -> []
  Just fmt
    | fmt == "all" -> bs
    | wide fmt -> map clean (reverse bs)
    | otherwise -> map clean (sortOn rank bs)
    where
      wide "w" = True
      wide _ = False
      rank (Left n)
        | fmt == "left" = 1 :: Int
        | n > 5 = 3
        | otherwise = 4
      rank (Right "") = 2
      rank _ = 3
      clean (Right s) = Right (strip s)
      clean x = x
      strip t
        | ('!' : cs) <- t = strip cs
        | (c : cs) <- t = c : strip cs
        | otherwise = ""
main :: IO ()
main = mapM_ (\m -> print (go m xs)) [Nothing, Just "all", Just "left", Just "w", Just "x"]
  where
    xs = [Right "a!b", Left 3, Right "", Left 9, Right "!c"]
