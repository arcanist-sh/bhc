-- succ and pred at Double and Float add or subtract one, also inside a
-- polymorphic Enum function; they were treated as Int.
nx :: Enum a => a -> a
nx = succ

pv :: Enum a => a -> a
pv = pred

main :: IO ()
main = do
  print (succ (1.5 :: Double), pred (1.5 :: Float))
  print (map succ [1.5, 2.5 :: Double], map pred [1.5 :: Float])
  print (nx (1.5 :: Double), pv (2.5 :: Double), nx 'a', pv (2 :: Int))
  print [1.5, 2 .. 4 :: Float]
