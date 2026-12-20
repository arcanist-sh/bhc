{-# LANGUAGE RankNTypes #-}
module Main where
applyAll :: (forall a. Show a => a -> String) -> (Int, Bool) -> String
applyAll f (x, y) = f x ++ f y
both :: (forall t. Foldable t => t Int -> Int) -> ([Int], Maybe Int) -> Int
both f (x, y) = f x + f y
newtype Sh = Sh { runSh :: forall a. Show a => a -> String }
num :: (forall a. Num a => a -> a) -> (Int, Double) -> (Int, Double)
num f (a, b) = (f a, f b)
main :: IO ()
main = do
  putStrLn (applyAll show (1, True))
  putStrLn (applyAll (\x -> show [x]) (1, True))
  print (both sum ([1, 2], Just 3))
  putStrLn (runSh (Sh (\x -> '<' : show x ++ ">")) (Just 'x'))
  print (num (\x -> x * x + 1) (3, 1.5))
