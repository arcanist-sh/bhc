-- Data.Functor.Identity shows and reads as base does, and has the
-- Foldable, Traversable, IsString and numeric instances of its argument.
{-# LANGUAGE OverloadedStrings #-}
import Data.Functor.Identity
import Data.Foldable (toList)

main :: IO ()
main = do
  print (Identity 3 :: Identity Int)
  print (Just (Identity (-3 :: Int)))
  print (read "Identity 5" :: Identity Int)
  print (Identity 1 == (Identity 2 :: Identity Int), compare (Identity 'a') (Identity 'b'))
  print (sum (Identity 4 :: Identity Int), toList (Identity 'x'), length (Identity 'y'))
  print (Identity 2 + 3 * 4 :: Identity Int)
  print (Identity 1.5 / 2 :: Identity Double)
  print (sqrt (Identity 2) :: Identity Double)
  print (truncate (Identity 2.7 :: Identity Double) :: Int)
  print (toInteger (Identity 9 :: Identity Int), Identity 9 `div` 2 :: Identity Int)
  print (succ (Identity 'a'), [Identity 1 .. Identity 3 :: Identity Int])
  print (Identity "ab" <> Identity "cd" :: Identity String)
  print (mempty :: Identity String)
  print ("lit" :: Identity String)
  r <- traverse (\x -> print x >> pure (x + 1)) (Identity (1 :: Int))
  print r
  print (runIdentity (do { a <- Identity 1; b <- pure 2; pure (a + b) }) :: Int)
