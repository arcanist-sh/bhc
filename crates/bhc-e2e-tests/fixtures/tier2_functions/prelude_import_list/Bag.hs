module Bag (Bag, mk, null, span) where

import Prelude hiding (null, span)

newtype Bag = Bag [Int]

mk :: [Int] -> Bag
mk = Bag

null :: Bag -> Bool
null (Bag xs) = case xs of { [] -> True; _ -> False }

span :: (Int -> Bool) -> Bag -> (Bag, Bag)
span p (Bag xs) = let (a, b) = go xs in (Bag a, Bag b)
  where
    go (y : ys) | p y = let (a, b) = go ys in (y : a, b)
    go ys = ([], ys)
