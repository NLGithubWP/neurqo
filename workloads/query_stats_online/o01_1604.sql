SELECT COUNT(*) FROM badges as b, users as u WHERE b.UserId= u.Id AND u.CreationDate<='2012-07-29 21:48:48'::timestamp AND u.UpVotes>=0;
