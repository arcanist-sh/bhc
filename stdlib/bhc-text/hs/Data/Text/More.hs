-- |
-- Module      : Data.Text.More
-- Description : The functions of Data.Text the builtin table lacks
-- License     : BSD-3-Clause
--
-- Written over the builtin operations. An import of "Data.Text" that uses one
-- of these names brings this module in.
module Data.Text.More
  ( copy, foldl1, foldl1', foldr1, foldr', mapAccumR, scanl1, scanr, scanr1
  , spanM, spanEndM, unfoldrN
  ) where

import Prelude hiding
  ( foldl1, foldr1, scanl1, scanr, scanr1
  )
import qualified Data.List
import Data.Text (Text)
import qualified Data.Text as T
import qualified Prelude

copy :: Text -> Text
copy t = T.concat [t, T.empty]

foldl1 :: (Char -> Char -> Char) -> Text -> Char
foldl1 f t = T.foldl f (T.head t) (T.tail t)

foldl1' :: (Char -> Char -> Char) -> Text -> Char
foldl1' f t = T.foldl' f (T.head t) (T.tail t)

foldr1 :: (Char -> Char -> Char) -> Text -> Char
foldr1 f t = T.foldr f (T.last t) (T.init t)

foldr' :: (Char -> a -> a) -> a -> Text -> a
foldr' f z t = Data.List.foldl' (flip f) z (Prelude.reverse (T.unpack t))

mapAccumR :: (a -> Char -> (a, Char)) -> a -> Text -> (a, Text)
mapAccumR f z t = fmap T.pack (Data.List.mapAccumR f z (T.unpack t))

scanl1 :: (Char -> Char -> Char) -> Text -> Text
scanl1 f t = T.pack (Prelude.scanl1 f (T.unpack t))

scanr :: (Char -> Char -> Char) -> Char -> Text -> Text
scanr f z t = T.pack (Prelude.scanr f z (T.unpack t))

scanr1 :: (Char -> Char -> Char) -> Text -> Text
scanr1 f t = T.pack (Prelude.scanr1 f (T.unpack t))

-- | The longest prefix whose characters satisfy a monadic predicate.
spanM :: Monad m => (Char -> m Bool) -> Text -> m (Text, Text)
spanM p t = go 0 (T.unpack t)
  where
    go n [] = return (T.splitAt n t)
    go n (c : cs) = do
      keep <- p c
      if keep then go (n + 1) cs else return (T.splitAt n t)

-- | The longest suffix whose characters satisfy a monadic predicate.
spanEndM :: Monad m => (Char -> m Bool) -> Text -> m (Text, Text)
spanEndM p t = go (T.length t) (Prelude.reverse (T.unpack t))
  where
    go n [] = return (T.splitAt n t)
    go n (c : cs) = do
      keep <- p c
      if keep then go (n - 1) cs else return (T.splitAt n t)

unfoldrN :: Int -> (a -> Maybe (Char, a)) -> a -> Text
unfoldrN n f z = T.pack (Prelude.take n (Data.List.unfoldr f z))
