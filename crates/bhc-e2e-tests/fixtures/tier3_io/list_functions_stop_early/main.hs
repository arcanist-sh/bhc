module Main where
main :: IO ()
main = do
  print (take 2 (1 : 2 : error "tail") :: [Int])
  print (take 0 (error "list") :: [Int])
  print (fst (splitAt 2 (1 : 2 : error "tail")) :: [Int])
  print (takeWhile (< 2) (1 : 2 : error "tail") :: [Int])
  print (zip [1, 2 :: Int] ('a' : 'b' : error "tail"))
  print ((case 1 : error "tail" of { x : _ -> x; [] -> 0 }) :: Int)
  print ((1 : 2 : error "tail") !! 1 :: Int)
  print (null (1 : error "tail" :: [Int]), elem 2 (1 : 2 : error "tail" :: [Int]))
  print (any even (1 : 2 : error "tail" :: [Int]), and [False, error "x"], lookup 1 ((1, 'a') : error "tail"  :: [(Int, Char)]))
  print (take 3 (map (* 2) (1 : 2 : 3 : error "tail")) :: [Int])
  print (take 2 (filter odd (1 : 2 : 3 : error "tail")) :: [Int])
