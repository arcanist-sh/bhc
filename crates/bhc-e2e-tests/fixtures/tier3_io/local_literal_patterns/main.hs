-- A local function matching a numeric literal, used at Integer, Int and
-- Double, recursive or not, with one or two arguments and a defaulted result.
fact :: Integer -> Integer -> Integer
fact 0 acc = acc
fact n acc = fact (n - 1) (acc * n)

main :: IO ()
main = do
  print (fact 20 1)
  let isZ 0 = True
      isZ _ = False
  print (isZ (0 :: Int), isZ (0 :: Integer), isZ (0 :: Double), isZ (5 :: Integer))
  let cnt 0 = 0
      cnt n = 1 + cnt (n - 1)
  print (cnt (3 :: Integer), cnt (4 :: Int))
  print (cnt (5 :: Integer) :: Int)
  print $ let go 0 acc = acc; go n acc = go (n - 1) (acc * n) in go (5 :: Int) 1
  print $ let go 0 acc = acc; go n acc = go (n - 1) (acc * n) in go (20 :: Integer) 1
  print $ let go :: Integer -> Integer -> Integer; go 0 acc = acc; go n acc = go (n - 1) (acc * n) in go 25 1
  let steps 0 acc = acc
      steps n acc = steps (n - 1) (acc + 1)
  print (steps (7 :: Integer) (0 :: Int))
  let half 1 = "one"
      half x = show (x / 2)
  print (half (1 :: Double), half (5 :: Double))
