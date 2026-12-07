-- A self-referential list bound locally (`let`/`where`): its inner cons was
-- one thunk, which `tail fibs` forced while it was being evaluated (<<loop>>).
main :: IO ()
main = do
  let fibs = 0 : 1 : zipWith (+) fibs (tail fibs) :: [Integer]
  print (take 15 fibs, fibs !! 90)
  print (take 10 lucas)
  let ones = 1 : ones :: [Int]
      abab = 'a' : 'b' : abab
  print (take 3 ones, take 5 abab)
  where
    lucas = 2 : 1 : zipWith (+) lucas (tail lucas) :: [Int]
