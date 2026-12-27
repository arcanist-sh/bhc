module Main where

import Control.Arrow
import qualified Control.Category as Cat
import qualified Data.Map as M

-- The arrow combinators at functions, at `Kleisli` and at a program's own
-- arrow, a state machine.
newtype Auto a b = Auto { step :: a -> (b, Auto a b) }

instance Cat.Category Auto where
  id = Auto (\a -> (a, Cat.id))
  Auto g . Auto f = Auto (\a -> let (b, f') = f a; (c, g') = g b in (c, g' Cat.. f'))

instance Arrow Auto where
  arr f = Auto (\a -> (f a, arr f))
  first (Auto f) = Auto (\(a, d) -> let (b, f') = f a in ((b, d), first f'))

instance ArrowChoice Auto where
  left (Auto f) = Auto go
    where
      go (Left a) = let (b, f') = f a in (Left b, left f')
      go (Right d) = (Right d, left (Auto f))

run :: Auto a b -> [a] -> [b]
run _ [] = []
run (Auto f) (x : xs) = let (y, a) = f x in y : run a xs

total :: Auto Int Int
total = go 0 where go n = Auto (\x -> let s = n + x in (s, go s))

average :: Auto Int Double
average = total &&& (arr (const 1) >>> total) >>^ \(s, n) -> fromIntegral s / fromIntegral n

halve :: Kleisli Maybe Int Int
halve = Kleisli (\n -> if even n then Just (n `div` 2) else Nothing)

both :: Arrow a => a b c -> a (b, b) (c, c)
both f = f *** f

main :: IO ()
main = do
  print (first (+ 1) (1 :: Int, 'a'), second length ('b', "xyz"))
  print (((+ 1) *** (* 2)) (3 :: Int, 4 :: Int), ((+ 1) &&& show) (3 :: Int))
  print (map (fst &&& snd) [(1 :: Int, 'x')], map (first negate) [(1 :: Int, 'x')])
  print (((+ 1) >>> (* 2)) (5 :: Int), ((+ 1) <<< (* 2)) (5 :: Int))
  print (left (+ 1) (Left 1 :: Either Int Char), right succ (Left 1 :: Either Int Char))
  print ((show ||| id) (Left 1 :: Either Int String), (succ +++ not) (Right True :: Either Int Bool))
  print (runKleisli (halve >>> halve) 12, runKleisli (halve >>> halve) 6)
  print (runKleisli (halve *** arr (+ 1)) (4, 1), runKleisli (halve &&& Cat.id) 8)
  print (runKleisli (halve <+> arr negate) 3, runKleisli (zeroArrow <+> halve) 4)
  print (runKleisli (left halve) (Left 5 :: Either Int Char), runKleisli (halve ||| arr length) (Right "abc"))
  print (runKleisli (Kleisli (\x -> [x, x * 10]) >>> Kleisli (\x -> [x, x + 1])) (1 :: Int))
  runKleisli (Kleisli print >>> arr (const 'z') >>> Kleisli print) (7 :: Int)
  print (run total [1, 2, 3], run average [2, 4, 9])
  print (run (both total) [(1, 10), (2, 20)], run (second total) [('a', 1), ('b', 2)])
  print (run (left total) [Left 1, Right 'x', Left 5], run (total ||| arr negate) [Left 1, Right 3, Left 2])
  print (app ((+ 1), 2 :: Int), loop (\(b, d) -> (b + 1, d)) 3 :: Int)
  print (both (+ 1) (1 :: Int, 2), runKleisli (both halve) (2, 4), returnA 'r')
  print (M.toList (M.map (fst &&& length . snd) (M.fromList [(1 :: Int, ('a', "bc"))])))
  print ((length ^>> (+ 1)) "abc", ((+ 1) <<^ length) "abc", (show ^<< (+ 1)) (1 :: Int))
