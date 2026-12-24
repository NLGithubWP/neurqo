SELECT COUNT(*) FROM posts as p, postLinks as pl, users as u WHERE p.Id = pl.PostId AND p.OwnerUserId = u.Id AND p.CommentCount<=4 AND u.CreationDate<='2013-05-09 07:16:48'::timestamp;
