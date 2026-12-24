SELECT COUNT(*) FROM votes as v, posts as p, users as u WHERE v.UserId = u.Id AND p.OwnerUserId = u.Id AND p.CommentCount>=1 AND u.CreationDate>='2011-08-21 15:59:44'::timestamp AND u.UpVotes>=0;
