import Data.List

main :: IO ()
main = do
  print (genericTake (2 :: Integer) "abc", genericDrop (1 :: Int) "abc")
  print (genericSplitAt (1 :: Integer) [1, 2, 3 :: Int])
  print (genericLength "abcd" :: Integer, genericLength [True] :: Int, (genericLength "ab" :: Double) / 4)
  print (genericReplicate (3 :: Integer) 'x', genericIndex "hello" (4 :: Integer))
  let s = genericTake (2 :: Int) "abc"
  let s = genericTake (2 :: Int) "abc"
  print s
  print (firstTwo "xyz", firstTwo [True, False, True], genericTake 2 [1 :: Int, 2, 3])
  print (map (genericTake (1 :: Integer)) ["ab", "cd"])

firstTwo :: [a] -> [a]
firstTwo = genericTake (2 :: Integer)
