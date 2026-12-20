-- |
-- Module      : Data.ByteString.Lazy.Char8.More
-- Description : The functions of Data.ByteString.Lazy.Char8
-- License     : BSD-3-Clause
--
-- Written over the builtin operations. An import of
-- "Data.ByteString.Lazy.Char8" that uses one of these names brings this module
-- in.
module Data.ByteString.Lazy.Char8.More
  ( break, span, cons, snoc, elem, foldl, foldl', foldr, index, last, map
  , singleton, all, any, indexMaybe, takeWhile, dropWhile, takeWhileEnd
  , dropWhileEnd, breakEnd, spanEnd, concatMap, count, partition, find
  , findIndex, findIndexEnd, findIndices, elemIndex, elemIndexEnd, elemIndices
  , notElem, foldr', foldl1, foldl1', foldr1, foldr1', maximum, minimum
  , groupBy, intersperse, mapAccumL, mapAccumR, scanl, scanl1, scanr, scanr1
  , replicate, split, splitWith, unfoldr, zip, zipWith, packZipWith, unzip
  , (!?), cons', uncons, unsnoc, head, filter, pack, unpack, hPutStrLn
  , putStrLn, lines, unlines, words, unwords, readInt, readInteger
  ) where

import Prelude hiding
  ( break, span, elem, foldl, foldr, last, map, all, any, takeWhile, dropWhile
  , concatMap, notElem, foldl1, foldr1, maximum, minimum, scanl, scanl1, scanr
  , scanr1, replicate, zip, zipWith, unzip, head, filter, putStrLn, lines
  , unlines, words, unwords
  )
import qualified Data.ByteString.Char8 as C
import Data.ByteString.Lazy (ByteString)
import qualified Data.ByteString.Lazy as L
import qualified Data.ByteString.Lazy.More as M
import Data.Char (isSpace)
import Data.Int (Int64)
import Data.Word (Word8)
import qualified Prelude
import System.IO (Handle, stdout)

infixl 9 !?

break :: (Char -> Bool) -> ByteString -> (ByteString, ByteString)
break a b = M.break (\x -> a (w2c x)) b

span :: (Char -> Bool) -> ByteString -> (ByteString, ByteString)
span a b = M.span (\x -> a (w2c x)) b

cons :: Char -> ByteString -> ByteString
cons a b = M.cons (c2w a) b

snoc :: ByteString -> Char -> ByteString
snoc a b = M.snoc a (c2w b)

elem :: Char -> ByteString -> Bool
elem a b = M.elem (c2w a) b

foldl :: (a -> Char -> a) -> a -> ByteString -> a
foldl a b c = M.foldl (\x y -> a x (w2c y)) b c

foldl' :: (a -> Char -> a) -> a -> ByteString -> a
foldl' a b c = M.foldl' (\x y -> a x (w2c y)) b c

foldr :: (Char -> a -> a) -> a -> ByteString -> a
foldr a b c = M.foldr (\x y -> a (w2c x) y) b c

index :: ByteString -> Int64 -> Char
index a b = w2c (M.index a b)

last :: ByteString -> Char
last a = w2c (M.last a)

map :: (Char -> Char) -> ByteString -> ByteString
map a b = M.map (\x -> c2w (a (w2c x))) b

singleton :: Char -> ByteString
singleton a = M.singleton (c2w a)

all :: (Char -> Bool) -> ByteString -> Bool
all a b = M.all (\x -> a (w2c x)) b

any :: (Char -> Bool) -> ByteString -> Bool
any a b = M.any (\x -> a (w2c x)) b

indexMaybe :: ByteString -> Int64 -> Maybe Char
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

count :: Char -> ByteString -> Int64
count a b = M.count (c2w a) b

partition :: (Char -> Bool) -> ByteString -> (ByteString, ByteString)
partition a b = M.partition (\x -> a (w2c x)) b

find :: (Char -> Bool) -> ByteString -> Maybe Char
find a b = fmap w2c (M.find (\x -> a (w2c x)) b)

findIndex :: (Char -> Bool) -> ByteString -> Maybe Int64
findIndex a b = M.findIndex (\x -> a (w2c x)) b

findIndexEnd :: (Char -> Bool) -> ByteString -> Maybe Int64
findIndexEnd a b = M.findIndexEnd (\x -> a (w2c x)) b

findIndices :: (Char -> Bool) -> ByteString -> [Int64]
findIndices a b = M.findIndices (\x -> a (w2c x)) b

elemIndex :: Char -> ByteString -> Maybe Int64
elemIndex a b = M.elemIndex (c2w a) b

elemIndexEnd :: Char -> ByteString -> Maybe Int64
elemIndexEnd a b = M.elemIndexEnd (c2w a) b

elemIndices :: Char -> ByteString -> [Int64]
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

replicate :: Int64 -> Char -> ByteString
replicate a b = M.replicate a (c2w b)

split :: Char -> ByteString -> [ByteString]
split a b = M.split (c2w a) b

splitWith :: (Char -> Bool) -> ByteString -> [ByteString]
splitWith a b = M.splitWith (\x -> a (w2c x)) b

unfoldr :: (a -> Maybe (Char, a)) -> a -> ByteString
unfoldr a b = M.unfoldr (\x -> fmap (\(w, s) -> (c2w w, s)) (a x)) b

zip :: ByteString -> ByteString -> [(Char, Char)]
zip a b = [(w2c x, w2c y) | (x, y) <- M.zip a b]

zipWith :: (Char -> Char -> a) -> ByteString -> ByteString -> [a]
zipWith a b c = M.zipWith (\x y -> a (w2c x) (w2c y)) b c

packZipWith :: (Char -> Char -> Char) -> ByteString -> ByteString -> ByteString
packZipWith a b c = M.packZipWith (\x y -> c2w (a (w2c x) (w2c y))) b c

unzip :: [(Char, Char)] -> (ByteString, ByteString)
unzip a = M.unzip [(c2w x, c2w y) | (x, y) <- a]

(!?) :: ByteString -> Int64 -> Maybe Char
(!?) = indexMaybe

cons' :: Char -> ByteString -> ByteString
cons' a b = M.cons' (c2w a) b

uncons :: ByteString -> Maybe (Char, ByteString)
uncons b
  | L.null b = Nothing
  | otherwise = Just (w2c (L.head b), L.tail b)

unsnoc :: ByteString -> Maybe (ByteString, Char)
unsnoc b = fmap (\(s, w) -> (s, w2c w)) (M.unsnoc b)

head :: ByteString -> Char
head b = w2c (L.head b)

filter :: (Char -> Bool) -> ByteString -> ByteString
filter p b = L.filter (p . w2c) b

pack :: [Char] -> ByteString
pack s = L.pack (Prelude.map c2w s)

unpack :: ByteString -> [Char]
unpack b = Prelude.map w2c (L.unpack b)

hPutStrLn :: Handle -> ByteString -> IO ()
hPutStrLn h b = L.hPutStr h (M.snoc b 10)

putStrLn :: ByteString -> IO ()
putStrLn = hPutStrLn stdout

-- | The lines, without their newline characters.
lines :: ByteString -> [ByteString]
lines b
  | L.null b = []
  | otherwise = case M.span (/= 10) b of
      (line, rest) -> line : lines (L.drop 1 rest)

unlines :: [ByteString] -> ByteString
unlines bs = M.concat [M.snoc b 10 | b <- bs]

words :: ByteString -> [ByteString]
words b = Prelude.filter (not . L.null) (M.splitWith (isSpace . w2c) b)

unwords :: [ByteString] -> ByteString
unwords bs = M.intercalate (M.singleton 32) bs

-- | A decimal integer, with an optional sign, at the start of the string.
readInt :: ByteString -> Maybe (Int, ByteString)
readInt b = case C.readInt (L.toStrict b) of
  Nothing -> Nothing
  Just (n, rest) -> Just (n, L.fromStrict rest)

-- | A decimal integer, with an optional sign, at the start of the string.
readInteger :: ByteString -> Maybe (Integer, ByteString)
readInteger b = case C.readInteger (L.toStrict b) of
  Nothing -> Nothing
  Just (n, rest) -> Just (n, L.fromStrict rest)

-- The character of a byte, and the byte of a character (its low 8 bits).
w2c :: Word8 -> Char
w2c w = toEnum (fromIntegral w)

c2w :: Char -> Word8
c2w c = fromIntegral (fromEnum c)
