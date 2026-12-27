-- |
-- Module      : Data.ByteString.Char8.More
-- Description : The functions of Data.ByteString.Char8 the builtin table lacks
-- License     : BSD-3-Clause
--
-- Written over the builtin operations. An import of "Data.ByteString.Char8"
-- that uses one of these names brings this module in.
module Data.ByteString.Char8.More
  ( all, any, (!?), indexMaybe, takeWhile, dropWhile, takeWhileEnd
  , dropWhileEnd, breakEnd, spanEnd, concatMap, count, filter, partition, find
  , findIndex, findIndexEnd, findIndices, elemIndex, elemIndexEnd, elemIndices
  , notElem, foldr', foldl1, foldl1', foldr1, foldr1', maximum, minimum
  , groupBy, intersperse, mapAccumL, mapAccumR, scanl, scanl1, scanr, scanr1
  , replicate, split, splitWith, unfoldr, unfoldrN, zip, zipWith, packZipWith
  , unzip, break, span, foldl, foldl', foldr, hPutStrLn, lines, unlines, words
  , unwords, dropSpace, strip, readInt, readInteger
  ) where

import Prelude hiding
  ( all, any, takeWhile, dropWhile, concatMap, filter, notElem, foldl1, foldr1
  , maximum, minimum, scanl, scanl1, scanr, scanr1, replicate, zip, zipWith
  , unzip, break, span, foldl, foldr, lines, unlines, words, unwords
  )
import Data.ByteString (ByteString)
import qualified Data.ByteString as B
import qualified Data.ByteString.More as M
import Data.Char (isSpace)
import qualified Data.List
import Data.Word (Word8)
import qualified Prelude
import System.IO (Handle)

infixl 9 !?

all :: (Char -> Bool) -> ByteString -> Bool
all a b = M.all (\x -> a (w2c x)) b

any :: (Char -> Bool) -> ByteString -> Bool
any a b = M.any (\x -> a (w2c x)) b

(!?) :: ByteString -> Int -> Maybe Char
(!?) = indexMaybe

indexMaybe :: ByteString -> Int -> Maybe Char
indexMaybe a b = fmap w2c (M.indexMaybe a b)

takeWhile :: (Char -> Bool) -> ByteString -> ByteString
takeWhile a b = M.takeWhile (\x -> a (w2c x)) b

dropWhile :: (Char -> Bool) -> ByteString -> ByteString
dropWhile a b = M.dropWhile (\x -> a (w2c x)) b

takeWhileEnd :: (Char -> Bool) -> ByteString -> ByteString
takeWhileEnd a b = M.takeWhileEnd (\x -> a (w2c x)) b

dropWhileEnd :: (Char -> Bool) -> ByteString -> ByteString
dropWhileEnd a b = M.dropWhileEnd (\x -> a (w2c x)) b

breakEnd :: (Char -> Bool) -> ByteString -> (ByteString, ByteString)
breakEnd a b = M.breakEnd (\x -> a (w2c x)) b

spanEnd :: (Char -> Bool) -> ByteString -> (ByteString, ByteString)
spanEnd a b = M.spanEnd (\x -> a (w2c x)) b

concatMap :: (Char -> ByteString) -> ByteString -> ByteString
concatMap a b = M.concatMap (\x -> a (w2c x)) b

count :: Char -> ByteString -> Int
count a b = M.count (c2w a) b

filter :: (Char -> Bool) -> ByteString -> ByteString
filter a b = M.filter (\x -> a (w2c x)) b

partition :: (Char -> Bool) -> ByteString -> (ByteString, ByteString)
partition a b = M.partition (\x -> a (w2c x)) b

find :: (Char -> Bool) -> ByteString -> Maybe Char
find a b = fmap w2c (M.find (\x -> a (w2c x)) b)

findIndex :: (Char -> Bool) -> ByteString -> Maybe Int
findIndex a b = M.findIndex (\x -> a (w2c x)) b

findIndexEnd :: (Char -> Bool) -> ByteString -> Maybe Int
findIndexEnd a b = M.findIndexEnd (\x -> a (w2c x)) b

findIndices :: (Char -> Bool) -> ByteString -> [Int]
findIndices a b = M.findIndices (\x -> a (w2c x)) b

elemIndex :: Char -> ByteString -> Maybe Int
elemIndex a b = M.elemIndex (c2w a) b

elemIndexEnd :: Char -> ByteString -> Maybe Int
elemIndexEnd a b = M.elemIndexEnd (c2w a) b

elemIndices :: Char -> ByteString -> [Int]
elemIndices a b = M.elemIndices (c2w a) b

notElem :: Char -> ByteString -> Bool
notElem a b = M.notElem (c2w a) b

foldr' :: (Char -> a -> a) -> a -> ByteString -> a
foldr' a b c = M.foldr' (\x y -> a (w2c x) y) b c

foldl1 :: (Char -> Char -> Char) -> ByteString -> Char
foldl1 a b = w2c (M.foldl1 (\x y -> c2w (a (w2c x) (w2c y))) b)

foldl1' :: (Char -> Char -> Char) -> ByteString -> Char
foldl1' a b = w2c (M.foldl1' (\x y -> c2w (a (w2c x) (w2c y))) b)

foldr1 :: (Char -> Char -> Char) -> ByteString -> Char
foldr1 a b = w2c (M.foldr1 (\x y -> c2w (a (w2c x) (w2c y))) b)

foldr1' :: (Char -> Char -> Char) -> ByteString -> Char
foldr1' a b = w2c (M.foldr1' (\x y -> c2w (a (w2c x) (w2c y))) b)

maximum :: ByteString -> Char
maximum a = w2c (M.maximum a)

minimum :: ByteString -> Char
minimum a = w2c (M.minimum a)

groupBy :: (Char -> Char -> Bool) -> ByteString -> [ByteString]
groupBy a b = M.groupBy (\x y -> a (w2c x) (w2c y)) b

intersperse :: Char -> ByteString -> ByteString
intersperse a b = M.intersperse (c2w a) b

mapAccumL :: (acc -> Char -> (acc, Char)) -> acc -> ByteString -> (acc, ByteString)
mapAccumL a b c = M.mapAccumL (\x y -> fmap c2w (a x (w2c y))) b c

mapAccumR :: (acc -> Char -> (acc, Char)) -> acc -> ByteString -> (acc, ByteString)
mapAccumR a b c = M.mapAccumR (\x y -> fmap c2w (a x (w2c y))) b c

scanl :: (Char -> Char -> Char) -> Char -> ByteString -> ByteString
scanl a b c = M.scanl (\x y -> c2w (a (w2c x) (w2c y))) (c2w b) c

scanl1 :: (Char -> Char -> Char) -> ByteString -> ByteString
scanl1 a b = M.scanl1 (\x y -> c2w (a (w2c x) (w2c y))) b

scanr :: (Char -> Char -> Char) -> Char -> ByteString -> ByteString
scanr a b c = M.scanr (\x y -> c2w (a (w2c x) (w2c y))) (c2w b) c

scanr1 :: (Char -> Char -> Char) -> ByteString -> ByteString
scanr1 a b = M.scanr1 (\x y -> c2w (a (w2c x) (w2c y))) b

replicate :: Int -> Char -> ByteString
replicate a b = M.replicate a (c2w b)

split :: Char -> ByteString -> [ByteString]
split a b = M.split (c2w a) b

splitWith :: (Char -> Bool) -> ByteString -> [ByteString]
splitWith a b = M.splitWith (\x -> a (w2c x)) b

unfoldr :: (a -> Maybe (Char, a)) -> a -> ByteString
unfoldr a b = M.unfoldr (\x -> fmap (\(w, s) -> (c2w w, s)) (a x)) b

unfoldrN :: Int -> (a -> Maybe (Char, a)) -> a -> (ByteString, Maybe a)
unfoldrN a b c = M.unfoldrN a (\x -> fmap (\(w, s) -> (c2w w, s)) (b x)) c

zip :: ByteString -> ByteString -> [(Char, Char)]
zip a b = [(w2c x, w2c y) | (x, y) <- M.zip a b]

zipWith :: (Char -> Char -> a) -> ByteString -> ByteString -> [a]
zipWith a b c = M.zipWith (\x y -> a (w2c x) (w2c y)) b c

packZipWith :: (Char -> Char -> Char) -> ByteString -> ByteString -> ByteString
packZipWith a b c = M.packZipWith (\x y -> c2w (a (w2c x) (w2c y))) b c

unzip :: [(Char, Char)] -> (ByteString, ByteString)
unzip a = M.unzip [(c2w x, c2w y) | (x, y) <- a]

break :: (Char -> Bool) -> ByteString -> (ByteString, ByteString)
break p b = B.break (p . w2c) b

span :: (Char -> Bool) -> ByteString -> (ByteString, ByteString)
span p b = B.span (p . w2c) b

foldl :: (a -> Char -> a) -> a -> ByteString -> a
foldl f z b = B.foldl (\a w -> f a (w2c w)) z b

foldl' :: (a -> Char -> a) -> a -> ByteString -> a
foldl' f z b = B.foldl' (\a w -> f a (w2c w)) z b

foldr :: (Char -> a -> a) -> a -> ByteString -> a
foldr f z b = B.foldr (\w a -> f (w2c w) a) z b

hPutStrLn :: Handle -> ByteString -> IO ()
hPutStrLn h b = M.hPut h (B.snoc b 10)

-- | The lines, without their newline characters.
lines :: ByteString -> [ByteString]
lines b
  | B.null b = []
  | otherwise = case B.span (/= 10) b of
      (line, rest) -> line : lines (B.drop 1 rest)

unlines :: [ByteString] -> ByteString
unlines bs = B.concat [B.snoc b 10 | b <- bs]

words :: ByteString -> [ByteString]
words b = Prelude.filter (not . B.null) (M.splitWith (isSpace . w2c) b)

unwords :: [ByteString] -> ByteString
unwords bs = M.intercalate (B.singleton 32) bs

dropSpace :: ByteString -> ByteString
dropSpace b = M.dropWhile (isSpace . w2c) b

strip :: ByteString -> ByteString
strip b = M.dropWhileEnd (isSpace . w2c) (dropSpace b)

-- | A decimal integer, with an optional sign, at the start of the string.
-- 'Nothing' as well for one outside the range of 'Int'.
readInt :: ByteString -> Maybe (Int, ByteString)
readInt b = case readInteger b of
  Just (n, rest)
    | n >= -9223372036854775808 && n <= 9223372036854775807 -> Just (fromInteger n, rest)
  _ -> Nothing

-- | A decimal integer, with an optional sign, at the start of the string.
readInteger :: ByteString -> Maybe (Integer, ByteString)
readInteger b = case B.uncons b of
  Just (45, rest) -> digits negate rest
  Just (43, rest) -> digits id rest
  _ -> digits id b
  where
    digits :: (Integer -> Integer) -> ByteString -> Maybe (Integer, ByteString)
    digits sign s = case B.span (\w -> w >= 48 && w <= 57) s of
      (ds, rest)
        | B.null ds -> Nothing
        | otherwise -> Just (sign (value ds), rest)
    value :: ByteString -> Integer
    value = Data.List.foldl' (\n w -> n * 10 + fromIntegral (w - 48)) 0 . B.unpack

-- The character of a byte, and the byte of a character (its low 8 bits).
w2c :: Word8 -> Char
w2c w = toEnum (fromIntegral w)

c2w :: Char -> Word8
c2w c = fromIntegral (fromEnum c)
