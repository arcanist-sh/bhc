-- A Bool read from a constructor field compared with a Bool argument
-- (#160): under the eager IO model the two words were compared, and a boxed
-- False never equalled an immediate one.
module Main where

data D = E | B D Bool D

f :: D -> Bool -> String
f (B _ g1 _) g2
  | g1 == g2 = "same"
  | otherwise = "diff"
f _ _ = "other"

g :: D -> Bool -> Bool
g (B _ x _) y = x /= y
g _ _ = False

main :: IO ()
main = do
  putStrLn (f (B E False E) False)
  putStrLn (f (B E True E) True)
  putStrLn (f (B E True E) False)
  print (g (B E True E) True, g (B E False E) True)
  print (map (== True) [True, False], (3 :: Int) > 2 == True)
